//! Descriptor set layouts, contents and binding checks.

use std::collections::BTreeMap;
use std::ops::BitOr;
use std::time::Instant;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_shader::{
    BindingClass, BindingPlanEntry, CbufBinding, MAX_SSBO_BIND_RANGE, ResourceAccess, ShaderStage,
    build_binding_plan, resolve_descriptor_binding, split_array_binding,
};

use super::fused_draw::DrawTransient;
use super::limits::Maxwell3dDeviceLimits;
use super::perf::Vk3dPerfAtomics;
use super::pipeline::{Maxwell3dVkPipeline, MergedStageBindings, StageSpirvSet, stage_to_vk_flags};
use super::ssbos::{ResidentSsboBuffers, ResolvedResidentSsbo};
use super::targets::TransientGraphicsStorageImage;
use super::textures::BoundTextureMap;
use super::vertex::{
    DUMMY_ZERO_VERTEX_INDEX_BYTES, Maxwell3dTopology, Maxwell3dVertexLayout,
    find_vertex_buffer_bytes,
};
use super::{Maxwell3dSharedSsboGroup, Res};
use crate::bindless_heap::BindlessHeap;
use crate::context_probe::vk_err;
use crate::kepler_compute_sink::{
    storage_image_linear_vk_format, validate_storage_image_format_compat_with_caps,
};
use crate::maxwell_3d_state::{Tex2dBindingSpec, tex_target_to_vk_types};
use crate::resident_surfaces::{FxHashMap, FxHashSet};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::upload_arena::{
    STATIC_UBO_POS_BIT, STATIC_UBO_REUSE_WINDOW, UBO_RING_REUSE_WINDOW, UboRingBuffer, UploadArena,
    ubo_pos_is_valid, ubo_pos_phys_off,
};
use crate::{VkBackendError as E, VkHeadlessContext};

const UNIFORM_KEEP_SETS: usize = 2048;
const UNIFORM_KEEP_MASK: usize = UNIFORM_KEEP_SETS - 1;
const UNIFORM_KEEP_WAYS: usize = 4;
pub(super) const PIPE_SET0_MAX_WHOLE_UBOS: usize = 4;
pub(super) const PIPE_SET0_MAX_SSBOS: usize = 8;
pub(super) const PIPE_SET0_MAX_IMGS: usize = 8;
const PIPE_SET0_CACHE_SLOTS: usize = 256;
const PIPE_SET0_CACHE_MASK: usize = PIPE_SET0_CACHE_SLOTS - 1;
const PIPE_SET0_CACHE_WAYS: usize = 4;
const FAST_SET0_L0_SLOTS: usize = 512;
const FAST_SET0_L0_MASK: usize = FAST_SET0_L0_SLOTS - 1;
const DESC_FAST_L1_SLOTS: usize = 16_384;
const DESC_FAST_L1_MASK: usize = DESC_FAST_L1_SLOTS - 1;

/// Compact 24-byte slot (`192 KiB` total for 8,192 slots — half the prior 384 KiB L2 footprint):
/// `(cbuf_id, pos_abs, upload_len, clear_gen)`. Because every entry lives in the single persistent
/// power-of-two `UboRingBuffer`, `vk::Buffer` is `ring.vk_buffer()` and physical offset is
/// `pos_abs & UBO_RING_MASK`.
#[derive(Clone, Copy)]
struct UniformKeepSlot {
    cbuf_id: u64,
    pos_abs: u64,
    upload_len: u32,
    clear_gen: u32,
}

impl UniformKeepSlot {
    const EMPTY: Self = Self {
        cbuf_id: 0,
        pos_abs: 0,
        upload_len: 0,
        clear_gen: 0,
    };
}

const UNIFORM_SEEN_SLOTS: usize = 16_384;
const UNIFORM_SEEN_MASK: usize = UNIFORM_SEEN_SLOTS - 1;

/// Persistent cross-frame 4-way set-associative cache (`8,192` slots, `192 KiB`, zero heap churn)
/// of `UboRingBuffer`-staged constant buffers keyed by `(cbuf_id, size)`, fronted by a 16-slot
/// per-binding-index L1 direct-mapped cache (`384 B`) so repeated UBO slots across consecutive
/// draws hit L1d in 2 cycles without hashing or probing the 192 KiB L2 table.
/// Entries stay valid while within their ring's reuse window; cross-frame UBOs evicted by the
/// dynamic ring are detected via `seen_ring_ids` and promoted into the `StaticUboSlab` region.
pub(super) struct UniformKeepCache {
    last_by_idx: [UniformKeepSlot; 16],
    sets: Box<[[UniformKeepSlot; UNIFORM_KEEP_WAYS]]>,
    seen_ring_ids: Box<[u64]>,
    clear_gen: u32,
}

impl Default for UniformKeepCache {
    fn default() -> Self {
        Self::new()
    }
}

impl UniformKeepCache {
    pub(super) fn new() -> Self {
        Self {
            last_by_idx: [UniformKeepSlot::EMPTY; 16],
            sets: vec![[UniformKeepSlot::EMPTY; UNIFORM_KEEP_WAYS]; UNIFORM_KEEP_SETS]
                .into_boxed_slice(),
            seen_ring_ids: vec![0_u64; UNIFORM_SEEN_SLOTS].into_boxed_slice(),
            clear_gen: 1,
        }
    }

    #[inline(always)]
    const fn set_idx(cbuf_id: u64, upload_len: u32) -> usize {
        let h = cbuf_id
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (upload_len as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        ((h >> 53) as usize) & UNIFORM_KEEP_MASK
    }

    #[inline(always)]
    const fn seen_idx(cbuf_id: u64) -> usize {
        ((cbuf_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50) as usize) & UNIFORM_SEEN_MASK
    }

    #[inline(always)]
    pub(super) fn clear_gen(&self) -> u32 {
        self.clear_gen
    }

    #[inline(always)]
    fn check_or_mark_seen(&mut self, cbuf_id: u64, upload_len: u32) -> bool {
        if cbuf_id == 0 || upload_len > 65_536 {
            return false;
        }
        let sidx = Self::seen_idx(cbuf_id);
        let slot = &mut self.seen_ring_ids[sidx];
        if *slot == cbuf_id {
            true
        } else {
            *slot = cbuf_id;
            false
        }
    }

    /// Looks up `(cbuf_id, upload_len)` checking the per-binding-index L1 slot first.
    /// Returns `Ok((phys_off, pos_abs))` on hit, or `Err((set_idx, promote_static))` on miss.
    #[inline(always)]
    pub(super) fn get_or_set_idx_for_binding(
        &mut self,
        binding_idx: usize,
        cbuf_id: u64,
        upload_len: u32,
        ring_head_abs: u64,
        static_head_abs: u64,
    ) -> Result<(u64, u64), (usize, bool)> {
        let cur_gen = self.clear_gen;
        let l1_idx = binding_idx & 15;
        let last = self.last_by_idx[l1_idx];
        if last.clear_gen == cur_gen && last.cbuf_id == cbuf_id && last.upload_len == upload_len {
            if ubo_pos_is_valid(last.pos_abs, ring_head_abs, static_head_abs) {
                return Ok((ubo_pos_phys_off(last.pos_abs), last.pos_abs));
            }
            let promote = self.check_or_mark_seen(cbuf_id, upload_len);
            return Err((Self::set_idx(cbuf_id, upload_len), promote));
        }
        let idx = Self::set_idx(cbuf_id, upload_len);
        let ways = &self.sets[idx];
        for slot in ways {
            if slot.clear_gen == cur_gen
                && slot.cbuf_id == cbuf_id
                && slot.upload_len == upload_len
            {
                if ubo_pos_is_valid(slot.pos_abs, ring_head_abs, static_head_abs) {
                    self.last_by_idx[l1_idx] = *slot;
                    return Ok((ubo_pos_phys_off(slot.pos_abs), slot.pos_abs));
                }
                let promote = self.check_or_mark_seen(cbuf_id, upload_len);
                return Err((idx, promote));
            }
        }
        let promote = self.check_or_mark_seen(cbuf_id, upload_len);
        Err((idx, promote))
    }

    #[inline(always)]
    pub(super) fn insert_at_set_after_miss_for_binding(
        &mut self,
        binding_idx: usize,
        idx: usize,
        cbuf_id: u64,
        upload_len: u32,
        pos_abs: u64,
    ) {
        let cur_gen = self.clear_gen;
        let entry = UniformKeepSlot {
            cbuf_id,
            pos_abs,
            upload_len,
            clear_gen: cur_gen,
        };
        self.last_by_idx[binding_idx & 15] = entry;
        let ways = &mut self.sets[idx];
        let mut victim = 0usize;
        let mut oldest_pos = u64::MAX;
        for (i, w) in ways.iter_mut().enumerate() {
            if w.clear_gen == cur_gen && w.cbuf_id == cbuf_id && w.upload_len == upload_len {
                *w = entry;
                return;
            }
            if w.clear_gen != cur_gen {
                victim = i;
                oldest_pos = 0;
            } else if oldest_pos != 0 && w.pos_abs < oldest_pos {
                oldest_pos = w.pos_abs;
                victim = i;
            }
        }
        if let Some(dst) = ways.get_mut(victim) {
            *dst = entry;
        }
    }

    pub(super) fn clear(&mut self) {
        self.seen_ring_ids.fill(0);
        self.clear_gen = self.clear_gen.wrapping_add(1);
        if self.clear_gen == 0 {
            self.last_by_idx = [UniformKeepSlot::EMPTY; 16];
            self.sets.fill([UniformKeepSlot::EMPTY; UNIFORM_KEEP_WAYS]);
            self.clear_gen = 1;
        }
    }
}

#[inline(always)]
fn fold_ubo_reuse(pos_abs: u64, min_dyn: &mut u64, min_static: &mut u64) {
    if (pos_abs & STATIC_UBO_POS_BIT) != 0 {
        *min_static = (*min_static).min(pos_abs & !STATIC_UBO_POS_BIT);
    } else {
        *min_dyn = (*min_dyn).min(pos_abs);
    }
}

#[inline(always)]
fn note_ubo_reuses(ring: &mut UboRingBuffer, min_dyn: u64, min_static: u64) {
    if min_dyn != u64::MAX {
        ring.note_reuse_dyn(min_dyn);
    }
    if min_static != u64::MAX {
        ring.note_reuse_static(min_static);
    }
}

/// Hot metadata header (72 B, ~1 cache line) for the 4-way per-layout fast descriptor-set cache
/// inside [`DescPrepScratch`]. Kept in SoA layout separate from [`PipeSet0ColdKeys`] so fast
/// generation hits never touch the 512 B SSBO/image key arrays and MRU rotation never memcpys
/// cold keys (256 × 4 × 72 B = 72 KiB fits comfortably inside L2 alongside `fast_set0_l0`).
#[derive(Clone, Copy)]
struct PipeSet0HotEntry {
    set_layout_raw: u64,
    clear_gen: u64,
    ring_buf_raw: u64,
    tex_gen: u64,
    ssbo_gen: u64,
    set: vk::DescriptorSet,
    whole_ubo_ranges: [u32; PIPE_SET0_MAX_WHOLE_UBOS],
    whole_ubo_len: u8,
    ssbo_len: u8,
    img_len: u8,
    cold_idx: u8,
}

impl PipeSet0HotEntry {
    const fn empty(cold_idx: u8) -> Self {
        Self {
            set_layout_raw: 0,
            clear_gen: 0,
            ring_buf_raw: 0,
            tex_gen: 0,
            ssbo_gen: 0,
            set: vk::DescriptorSet::null(),
            whole_ubo_ranges: [0; PIPE_SET0_MAX_WHOLE_UBOS],
            whole_ubo_len: 0,
            ssbo_len: 0,
            img_len: 0,
            cold_idx,
        }
    }

    const EMPTY_WAYS: [Self; PIPE_SET0_CACHE_WAYS] = [
        Self::empty(0),
        Self::empty(1),
        Self::empty(2),
        Self::empty(3),
    ];
}

#[derive(Clone, Copy)]
struct PipeSet0ColdKeys {
    ssbo_keys: [BufferKey; PIPE_SET0_MAX_SSBOS],
    img_keys: [ImageKey; PIPE_SET0_MAX_IMGS],
}

impl PipeSet0ColdKeys {
    const EMPTY: Self = Self {
        ssbo_keys: [(0, 0, 0, 0); PIPE_SET0_MAX_SSBOS],
        img_keys: [(0, 0, 0, 0); PIPE_SET0_MAX_IMGS],
    };
}

#[inline]
const fn pipe_set0_slot(layout_raw: u64) -> usize {
    ((layout_raw.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize) & PIPE_SET0_CACHE_MASK
}

#[derive(Clone, Copy)]
struct LastFastSet0Ubos {
    set_raw: u64,
    layout_raw: u64,
    ring_buf_raw: u64,
    min_dyn_pos_abs: u64,
    min_static_pos_abs: u64,
    clear_gen: u32,
    cbuf_count: u8,
    all_ids_nonzero: bool,
    cbuf_ids: [u64; 16],
    cbuf_lens: [u32; 16],
    dyn_offsets: [u32; 16],
}

impl LastFastSet0Ubos {
    const EMPTY: Self = Self {
        set_raw: 0,
        layout_raw: 0,
        ring_buf_raw: 0,
        min_dyn_pos_abs: u64::MAX,
        min_static_pos_abs: u64::MAX,
        clear_gen: 0,
        cbuf_count: 0,
        all_ids_nonzero: false,
        cbuf_ids: [0; 16],
        cbuf_lens: [0; 16],
        dyn_offsets: [0; 16],
    };

    #[inline(always)]
    const fn is_within_reuse_windows(&self, dyn_head: u64, static_head: u64) -> bool {
        (self.min_dyn_pos_abs == u64::MAX
            || dyn_head.saturating_sub(self.min_dyn_pos_abs) <= UBO_RING_REUSE_WINDOW)
            && (self.min_static_pos_abs == u64::MAX
                || static_head.saturating_sub(self.min_static_pos_abs) <= STATIC_UBO_REUSE_WINDOW)
    }
}

/// Reusable scratch storage for [`prepare_descriptors`], eliminating ~1.7 KiB of per-draw stack
/// zero-initialization (including `[u32; MAX_DYNAMIC_UBOS]`) and per-draw heap allocations on
/// `vk-maxwell3d`.
pub(super) struct DescPrepScratch {
    pub(super) bufs: Vec<(u32, vk::DescriptorBufferInfo)>,
    pub(super) ssbos: Vec<(u32, vk::DescriptorBufferInfo)>,
    pub(super) imgs: Vec<(u32, vk::DescriptorImageInfo)>,
    pub(super) texel_bufs: Vec<(u32, vk::BufferView)>,
    pub(super) dyn_offsets: [u32; MAX_DYNAMIC_UBOS],
    fast_set0_l0: Box<[LastFastSet0Ubos]>,
    pipe_set0_hot: Box<[[PipeSet0HotEntry; PIPE_SET0_CACHE_WAYS]]>,
    pipe_set0_cold: Box<[[PipeSet0ColdKeys; PIPE_SET0_CACHE_WAYS]]>,
}

impl Default for DescPrepScratch {
    fn default() -> Self {
        Self {
            bufs: Vec::new(),
            ssbos: Vec::new(),
            imgs: Vec::new(),
            texel_bufs: Vec::new(),
            dyn_offsets: [0; MAX_DYNAMIC_UBOS],
            fast_set0_l0: vec![LastFastSet0Ubos::EMPTY; FAST_SET0_L0_SLOTS].into_boxed_slice(),
            pipe_set0_hot: vec![PipeSet0HotEntry::EMPTY_WAYS; PIPE_SET0_CACHE_SLOTS]
                .into_boxed_slice(),
            pipe_set0_cold: vec![
                [PipeSet0ColdKeys::EMPTY; PIPE_SET0_CACHE_WAYS];
                PIPE_SET0_CACHE_SLOTS
            ]
            .into_boxed_slice(),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "inserts a validated persistent set-0 handle into the 4-way per-layout SoA MRU cache"
)]
fn put_pipe_set0_cache(
    hot_cache: &mut [[PipeSet0HotEntry; PIPE_SET0_CACHE_WAYS]],
    cold_cache: &mut [[PipeSet0ColdKeys; PIPE_SET0_CACHE_WAYS]],
    pipe: &Maxwell3dVkPipeline,
    clear_gen: u64,
    ring_raw: u64,
    tex_gen: u64,
    ssbo_gen: u64,
    buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
    ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
    image_infos: &[(u32, vk::DescriptorImageInfo)],
    set: vk::DescriptorSet,
) {
    if ssbo_infos.len() > PIPE_SET0_MAX_SSBOS || image_infos.len() > PIPE_SET0_MAX_IMGS {
        return;
    }
    let mut whole_ubo_ranges = [0u32; PIPE_SET0_MAX_WHOLE_UBOS];
    let mut whole_ubo_len = 0usize;
    if pipe.has_whole_buffer_cbuf {
        if buffer_infos.len() != pipe.cbuf_bindings.len() {
            return;
        }
        for (spec, &(_, ref info)) in pipe.cbuf_bindings.iter().zip(buffer_infos.iter()) {
            if spec.whole_buffer {
                let Ok(range_u32) = u32::try_from(info.range) else {
                    return;
                };
                let Some(dst) = whole_ubo_ranges.get_mut(whole_ubo_len) else {
                    return;
                };
                *dst = range_u32;
                whole_ubo_len += 1;
            }
        }
    }
    let layout_raw = vk::Handle::as_raw(pipe.descriptor_set_layout);
    let slot_idx = pipe_set0_slot(layout_raw);
    let (Some(ways), Some(cold_ways)) = (hot_cache.get_mut(slot_idx), cold_cache.get_mut(slot_idx))
    else {
        return;
    };
    // Replace matching set or stale slot if present, reusing its fixed cold-key slot in place.
    let mut victim = PIPE_SET0_CACHE_WAYS - 1;
    for (i, w) in ways.iter().enumerate() {
        if w.set == set || w.set == vk::DescriptorSet::null() || w.clear_gen != clear_gen {
            victim = i;
            break;
        }
    }
    let cold_idx = ways[victim].cold_idx;
    if let Some(cold) = cold_ways.get_mut(usize::from(cold_idx)) {
        for (k, info) in cold.ssbo_keys.iter_mut().zip(ssbo_infos.iter()) {
            *k = buffer_key(info);
        }
        for (k, info) in cold.img_keys.iter_mut().zip(image_infos.iter()) {
            *k = image_key(info);
        }
    }
    let entry = PipeSet0HotEntry {
        set_layout_raw: layout_raw,
        clear_gen,
        ring_buf_raw: ring_raw,
        tex_gen,
        ssbo_gen,
        set,
        whole_ubo_ranges,
        whole_ubo_len: whole_ubo_len as u8,
        ssbo_len: ssbo_infos.len() as u8,
        img_len: image_infos.len() as u8,
        cold_idx,
    };
    if victim > 0 {
        ways[..=victim].rotate_right(1);
    }
    ways[0] = entry;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CbufBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) stage_flags: vk::ShaderStageFlags,
    /// Bytes that the shader declares.
    pub(crate) min_bytes: u64,
    /// The shader reads at computed offsets. The descriptor covers the bytes that the draw brought,
    /// not all that is declared: past its range the host reads zero, as the hardware does past the
    /// size the guest bound.
    pub(crate) whole_buffer: bool,
    /// Emitted in SPIR-V as `StorageClass::StorageBuffer` (`NonWritable`) so pipelines exceeding
    /// `maxDescriptorSetUniformBuffersDynamic` stay dynamic via `STORAGE_BUFFER_DYNAMIC`.
    pub(crate) as_storage_buffer: bool,
}

impl CbufBindingSpec {
    /// Bytes to bind when the draw brought `data_len`.
    fn bound_bytes(&self, data_len: usize) -> u64 {
        if self.whole_buffer {
            u64::try_from(data_len)
                .unwrap_or(u64::MAX)
                .clamp(16, self.min_bytes)
        } else {
            self.min_bytes
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SsboBindingSpec {
    pub(crate) stage: ShaderStage,
    /// Slot of the buffer, or of the first element of its array.
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) writable: bool,
    pub(crate) min_bytes: u64,
}

/// Borrowed 2D storage image input for graphics draws (`SULD`/`SUST`/`SUATOM` in set 0).
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dStorageImageInput<'a> {
    pub stage: ShaderStage,
    pub descriptor_binding: u32,
    pub target: viberden_shader::TexTarget,
    pub vk_format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub writable: bool,
    pub pixels: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StorageImageBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) format: viberden_shader::ir::StorageImageFormat,
    pub(crate) readable: bool,
    pub(crate) writable: bool,
}

fn cbuf_min_bytes(max_byte_offset: u32) -> u64 {
    let vec4_count = u64::from(max_byte_offset / 16).saturating_add(1);
    vec4_count.saturating_mul(16)
}

#[cfg(test)]
pub(crate) fn merge_cbuf_bindings(
    vs_cbufs: &[CbufBinding],
    fs_cbufs: &[CbufBinding],
) -> Res<Vec<CbufBindingSpec>> {
    merge_cbuf_bindings_stages(&[
        (ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX, vs_cbufs),
        (
            ShaderStage::Fragment,
            vk::ShaderStageFlags::FRAGMENT,
            fs_cbufs,
        ),
    ])
}

pub(super) fn merge_cbuf_bindings_stages(
    stage_lists: &[(ShaderStage, vk::ShaderStageFlags, &[CbufBinding])],
) -> Res<Vec<CbufBindingSpec>> {
    let mut merged: BTreeMap<u32, CbufBindingSpec> = BTreeMap::new();
    for &(stage, stage_flags, cbufs) in stage_lists {
        for c in cbufs {
            let expected_binding = resolve_descriptor_binding(stage, BindingClass::Ubo, c.binding)
                .map_err(E::Shader)?;
            let spec = CbufBindingSpec {
                stage,
                slot: c.binding,
                descriptor_binding: c.descriptor_binding,
                stage_flags,
                min_bytes: cbuf_min_bytes(c.max_byte_offset),
                whole_buffer: c.reads_whole_buffer(),
                as_storage_buffer: false,
            };
            if merged.insert(c.descriptor_binding, spec).is_some() {
                return Err(E::RecorderStateViolation(
                    "cbuf_descriptor_binding_collision",
                ));
            }
            if c.descriptor_binding != expected_binding {
                return Err(E::RecorderStateViolation(
                    "cbuf_descriptor_binding_mismatch",
                ));
            }
        }
    }
    Ok(merged.into_values().collect())
}

/// Canonical key for interning set-0 `VkDescriptorSetLayout` handles across pipelines:
/// `(binding, descriptor_type_raw, descriptor_count, stage_flags_raw)`.
type Set0LayoutKey = Vec<(u32, i32, u32, u32)>;

/// Session-scoped interning cache for graphics `VkDescriptorSetLayout` and `VkPipelineLayout`
/// handles.
///
/// Sharing identical descriptor set layouts across pipelines enables cross-pipeline hits in
/// [`DescSetCache`] and preserves pipeline-layout compatibility for set 1 (the bindless texture
/// heap) across pipeline switches.
#[derive(Default)]
pub(crate) struct PipelineLayoutCache {
    set0_layouts: FxHashMap<Set0LayoutKey, vk::DescriptorSetLayout>,
    heap_set_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layouts:
        FxHashMap<(vk::DescriptorSetLayout, vk::DescriptorSetLayout, bool), vk::PipelineLayout>,
}

impl PipelineLayoutCache {
    /// Interns `(set0_layout, heap_set_layout, pipeline_layout)` for the given merged graphics
    /// bindings. Destroyed in [`Self::destroy`] after all compiled pipelines are destroyed.
    pub(super) fn get_or_create_graphics(
        &mut self,
        dev: &ash::Device,
        merged: &MergedStageBindings,
        use_dynamic_ubos: bool,
        uses_heap: bool,
        reads_instance_id: bool,
    ) -> Res<(vk::DescriptorSetLayout, vk::DescriptorSetLayout, vk::PipelineLayout)> {
        let vk_bindings = build_set0_layout_bindings(
            &merged.cbuf,
            use_dynamic_ubos,
            &merged.ssbo,
            &merged.tex2d,
            &merged.storage_img,
        )?;
        let set0 = if vk_bindings.is_empty() && !uses_heap {
            vk::DescriptorSetLayout::null()
        } else {
            let key: Set0LayoutKey = vk_bindings
                .iter()
                .map(|b| {
                    (
                        b.binding,
                        b.descriptor_type.as_raw(),
                        b.descriptor_count,
                        b.stage_flags.as_raw(),
                    )
                })
                .collect();
            if let Some(&cached) = self.set0_layouts.get(&key) {
                cached
            } else {
                let dsl_info =
                    vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
                // SAFETY: `dev` is live and `vk_bindings` lives across `vkCreateDescriptorSetLayout`.
                let created = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
                    .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))?;
                self.set0_layouts.insert(key, created);
                created
            }
        };
        let heap = if uses_heap {
            if let Some(cached) = self.heap_set_layout {
                cached
            } else {
                let created = crate::bindless_heap::create_heap_set_layout(dev)?;
                self.heap_set_layout = Some(created);
                created
            }
        } else {
            vk::DescriptorSetLayout::null()
        };
        let pl_key = (set0, heap, reads_instance_id);
        let pipeline_layout = if let Some(&cached) = self.pipeline_layouts.get(&pl_key) {
            cached
        } else {
            let mut set_layouts = [vk::DescriptorSetLayout::null(); 2];
            let mut count = 0_usize;
            if set0 != vk::DescriptorSetLayout::null() {
                if let Some(slot) = set_layouts.get_mut(count) {
                    *slot = set0;
                    count = count.saturating_add(1);
                }
            }
            if heap != vk::DescriptorSetLayout::null() {
                if let Some(slot) = set_layouts.get_mut(count) {
                    *slot = heap;
                    count = count.saturating_add(1);
                }
            }
            let active_sets = set_layouts.get(..count).unwrap_or(&[]);
            let push_ranges = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: viberden_shader::DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.offset,
                size: viberden_shader::DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.size,
            }];
            let mut pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(active_sets);
            if reads_instance_id {
                pl_info = pl_info.push_constant_ranges(&push_ranges);
            }
            // SAFETY: `dev` is live and `active_sets` contains valid layouts created on `dev`.
            let created = unsafe { dev.create_pipeline_layout(&pl_info, None) }
                .map_err(|e| vk_err("vkCreatePipelineLayout", e))?;
            self.pipeline_layouts.insert(pl_key, created);
            created
        };
        Ok((set0, heap, pipeline_layout))
    }

    /// Destroys all interned pipeline layouts and descriptor set layouts. Caller must ensure
    /// device is idle and all pipelines referencing these layouts have already been destroyed.
    pub(crate) fn destroy(&mut self, dev: &ash::Device) {
        for (_, pl) in self.pipeline_layouts.drain() {
            if pl != vk::PipelineLayout::null() {
                // SAFETY: Device is idle and all pipelines referencing `pl` are destroyed.
                unsafe { dev.destroy_pipeline_layout(pl, None) };
            }
        }
        for (_, dsl) in self.set0_layouts.drain() {
            if dsl != vk::DescriptorSetLayout::null() {
                // SAFETY: All pipeline layouts referencing `dsl` are destroyed.
                unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
            }
        }
        if let Some(heap) = self.heap_set_layout.take()
            && heap != vk::DescriptorSetLayout::null()
        {
            // SAFETY: All pipeline layouts referencing `heap` are destroyed.
            unsafe { dev.destroy_descriptor_set_layout(heap, None) };
        }
    }
}

#[inline]
const fn cbuf_desc_type(use_dynamic_ubos: bool, as_storage_buffer: bool) -> vk::DescriptorType {
    match (use_dynamic_ubos, as_storage_buffer) {
        (true, false) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        (true, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        (false, false) => vk::DescriptorType::UNIFORM_BUFFER,
        (false, true) => vk::DescriptorType::STORAGE_BUFFER,
    }
}

fn build_set0_layout_bindings(
    cbuf_bindings: &[CbufBindingSpec],
    use_dynamic_ubos: bool,
    ssbo_bindings: &[SsboBindingSpec],
    tex2d_bindings: &[Tex2dBindingSpec],
    storage_image_bindings: &[StorageImageBindingSpec],
) -> Res<Vec<vk::DescriptorSetLayoutBinding<'static>>> {
    if cbuf_bindings.is_empty()
        && ssbo_bindings.is_empty()
        && tex2d_bindings.is_empty()
        && storage_image_bindings.is_empty()
    {
        return Ok(Vec::new());
    }
    let mut plan_entries = Vec::with_capacity(
        cbuf_bindings
            .len()
            .saturating_add(ssbo_bindings.len())
            .saturating_add(tex2d_bindings.len())
            .saturating_add(storage_image_bindings.len()),
    );
    for spec in cbuf_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::Ubo,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: u32::try_from(spec.min_bytes).unwrap_or(u32::MAX),
            access: ResourceAccess::ReadOnly,
        });
    }
    // The elements of an array of descriptors share a binding.
    let ssbo_len = |binding: u32| {
        let elements = ssbo_bindings
            .iter()
            .filter(|spec| split_array_binding(spec.descriptor_binding).0 == binding);
        u32::try_from(elements.count()).unwrap_or(u32::MAX).max(1)
    };
    for spec in ssbo_bindings {
        if split_array_binding(spec.descriptor_binding).1 != 0 {
            continue;
        }
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::Ssbo,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: u32::try_from(spec.min_bytes).unwrap_or(u32::MAX),
            access: if spec.writable {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            },
        });
    }
    for spec in tex2d_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::CombinedImageSampler,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: 0,
            access: ResourceAccess::ReadOnly,
        });
    }
    for spec in storage_image_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::StorageImage,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: 0,
            access: if spec.writable {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            },
        });
    }
    let plan = build_binding_plan(plan_entries).map_err(E::Shader)?;
    let vk_bindings: Vec<vk::DescriptorSetLayoutBinding<'static>> = plan
        .entries
        .iter()
        .map(|entry| {
            let desc_ty = if entry.class == BindingClass::Ubo {
                let as_ssbo = cbuf_bindings
                    .iter()
                    .any(|s| s.descriptor_binding == entry.binding && s.as_storage_buffer);
                cbuf_desc_type(use_dynamic_ubos, as_ssbo)
            } else if entry.class == BindingClass::CombinedImageSampler
                && tex2d_bindings
                    .iter()
                    .any(|s| s.descriptor_binding == entry.binding && s.is_texel_buffer)
            {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            } else {
                vk::DescriptorType::from_raw(entry.class.vk_descriptor_type_raw())
            };
            vk::DescriptorSetLayoutBinding::default()
                .binding(entry.binding)
                .descriptor_type(desc_ty)
                .descriptor_count(if entry.class == BindingClass::Ssbo {
                    ssbo_len(entry.binding)
                } else {
                    1
                })
                .stage_flags(stage_to_vk_flags(entry.stage))
        })
        .collect();
    Ok(vk_bindings)
}

pub(super) fn validate_cbuf_upload_range(
    data_len: usize,
    min_bytes: u64,
    max_uniform_buffer_range: u32,
) -> Res<(u64, usize)> {
    if min_bytes > u64::from(max_uniform_buffer_range) {
        return Err(E::RecorderStateViolation(
            "cbuf_exceeds_max_uniform_buffer_range",
        ));
    }
    let data_len_u64 =
        u64::try_from(data_len).map_err(|_| E::RecorderStateViolation("cbuf_size_overflow"))?;
    if data_len_u64 < min_bytes {
        return Err(E::RecorderStateViolation("cbuf_buffer_too_small"));
    }
    let min_usize =
        usize::try_from(min_bytes).map_err(|_| E::RecorderStateViolation("cbuf_size_overflow"))?;
    Ok((min_bytes, min_usize))
}

/// Compact bitmask + optional 1-byte index lookup table for a draw's constant buffers.
///
/// For typical draws (`cbufs.len() <= 8`), skips initializing the 126-byte `indices` array and
/// performs a cache-hot linear scan over the 2–8 entries.
struct CbufIndexTable {
    seen_mask: [u32; 7],
    indexed: bool,
    indices: [[u8; 18]; 7],
}

#[inline]
const fn graphics_stage_index(stage: ShaderStage) -> Option<usize> {
    match stage {
        ShaderStage::Vertex => Some(0),
        ShaderStage::TessControl => Some(1),
        ShaderStage::TessEval => Some(2),
        ShaderStage::Geometry => Some(3),
        ShaderStage::Fragment => Some(4),
        ShaderStage::Task => Some(5),
        ShaderStage::Mesh => Some(6),
        ShaderStage::Compute => None,
    }
}

/// Borrowed view over either raw byte slices (non-resident/exact draws) or owned [`CbufData`]
/// entries (resident worker draws), letting the hot `UniformKeepCache` hit loop inspect lengths
/// without constructing temporary slice arrays or dereferencing `Arc<FoundConstants>`.
#[derive(Clone, Copy)]
pub(crate) enum CbufSlices<'a> {
    Raw(&'a [(ShaderStage, u32, &'a [u8])]),
    Owned(&'a [(ShaderStage, u32, crate::maxwell_3d_sink::CbufData)]),
}

impl<'a> CbufSlices<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::Raw(s) => s.len(),
            Self::Owned(s) => s.len(),
        }
    }

    #[inline]
    fn stage_slot(self, idx: usize) -> Option<(ShaderStage, u32)> {
        match self {
            Self::Raw(s) => s.get(idx).map(|&(st, sl, _)| (st, sl)),
            Self::Owned(s) => s.get(idx).map(|(st, sl, _)| (*st, *sl)),
        }
    }

    #[inline]
    fn slice_at(self, idx: usize) -> Option<&'a [u8]> {
        match self {
            Self::Raw(s) => s.get(idx).map(|&(_, _, b)| b),
            Self::Owned(s) => s.get(idx).map(|(_, _, d)| d.as_slice()),
        }
    }

    #[inline]
    fn len_at(self, idx: usize) -> Option<usize> {
        match self {
            Self::Raw(s) => s.get(idx).map(|&(_, _, b)| b.len()),
            Self::Owned(s) => s.get(idx).map(|(_, _, d)| d.len()),
        }
    }

    #[inline]
    fn pre_staged_at(self, idx: usize) -> Option<(u16, u64, u32, u32)> {
        match self {
            Self::Raw(_) => None,
            Self::Owned(s) => s.get(idx).and_then(|(_, _, d)| d.as_pre_staged()),
        }
    }
}

#[inline]
fn validate_cbufs_compact(cbufs: CbufSlices<'_>) -> Res<CbufIndexTable> {
    let mut seen_mask = [0u32; 7];
    let len = cbufs.len();
    let use_indices = len > 8;
    let mut indices = if use_indices {
        [[u8::MAX; 18]; 7]
    } else {
        // Zero-initialized only when not used (or elided entirely by the optimizer on `indexed == false`).
        [[0u8; 18]; 7]
    };
    for idx in 0..len {
        let Some((stage, slot)) = cbufs.stage_slot(idx) else {
            break;
        };
        let Some(stage_idx) = graphics_stage_index(stage) else {
            return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
        };
        let slot_idx = usize::try_from(slot)
            .map_err(|_| E::RecorderStateViolation("unsupported_cbuf_slot"))?;
        if slot_idx < 18 {
            let bit = 1u32 << slot_idx;
            if let Some(mask) = seen_mask.get_mut(stage_idx) {
                if (*mask & bit) != 0 {
                    return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
                }
                *mask |= bit;
            }
            if use_indices
                && let Some(cell) = indices
                    .get_mut(stage_idx)
                    .and_then(|slots| slots.get_mut(slot_idx))
                && let Ok(idx_u8) = u8::try_from(idx)
                && idx_u8 != u8::MAX
            {
                *cell = idx_u8;
            }
        } else {
            // Rare slot >= 18 fallback: verify uniqueness linearly over earlier entries.
            for prev_idx in 0..idx {
                if cbufs.stage_slot(prev_idx) == Some((stage, slot)) {
                    return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
                }
            }
        }
    }
    Ok(CbufIndexTable {
        seen_mask,
        indexed: use_indices,
        indices,
    })
}

#[inline]
fn lookup_cbuf_index_compact(
    table: &CbufIndexTable,
    cbufs: CbufSlices<'_>,
    stage: ShaderStage,
    slot: u32,
) -> Option<usize> {
    let stage_idx = graphics_stage_index(stage)?;
    if let Ok(slot_idx) = usize::try_from(slot)
        && slot_idx < 18
    {
        let bit = 1u32 << slot_idx;
        if (table.seen_mask.get(stage_idx).copied().unwrap_or(0) & bit) == 0 {
            return None;
        }
        if table.indexed {
            let idx_u8 = table
                .indices
                .get(stage_idx)
                .and_then(|slots| slots.get(slot_idx))
                .copied()
                .unwrap_or(u8::MAX);
            if idx_u8 != u8::MAX {
                return Some(usize::from(idx_u8));
            }
        }
    }
    for i in 0..cbufs.len() {
        if cbufs.stage_slot(i) == Some((stage, slot)) {
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
#[inline]
fn lookup_cbuf_compact<'a>(
    table: &CbufIndexTable,
    cbufs: CbufSlices<'a>,
    cbuf_ids: &[u64],
    stage: ShaderStage,
    slot: u32,
) -> Option<(&'a [u8], u64)> {
    let idx = lookup_cbuf_index_compact(table, cbufs, stage, slot)?;
    let bytes = cbufs.slice_at(idx)?;
    Some((bytes, cbuf_ids.get(idx).copied().unwrap_or(0)))
}

#[cfg(test)]
pub(super) fn validate_and_index_cbufs<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
) -> Res<BTreeMap<(u8, u32), &'a [u8]>> {
    let mut provided = BTreeMap::new();
    for &(stage, slot, bytes) in cbufs {
        if !matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Fragment
        ) {
            return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
        }
        if provided.insert((stage.as_u8(), slot), bytes).is_some() {
            return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
        }
    }
    Ok(provided)
}

fn create_graphics_storage_image_and_mem(
    ctx: &VkHeadlessContext,
    input: &Maxwell3dStorageImageInput<'_>,
    vk_format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory, vk::ImageViewType)> {
    let (image_type, view_type, flags) = tex_target_to_vk_types(input.target);
    let (h, dev) = dev_handles(ctx)?;
    let img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(image_type)
        .format(vk_format)
        .extent(vk::Extent3D {
            width: input.width,
            height: input.height,
            depth: input.depth,
        })
        .mip_levels(1)
        .array_layers(input.array_layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(Lay::UNDEFINED);
    // SAFETY: `dev` is live and `img_info` uses validated dimensions/format.
    let image =
        unsafe { dev.create_image(&img_info, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
    // SAFETY: `image` belongs to `dev`.
    let reqs = unsafe { dev.get_image_memory_requirements(image) };
    let (memory, _) = match crate::resources::alloc_mem_preferred(
        h,
        dev,
        reqs,
        Mpf::DEVICE_LOCAL,
        Mpf::DEVICE_LOCAL,
        true,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            // SAFETY: Allocation failed; `image` is unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    // SAFETY: `image` and `memory` belong to `dev` with matching requirements.
    if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
        // SAFETY: Bind failed; destroy `image` before freeing `memory`.
        unsafe { dev.destroy_image(image, None) };
        // SAFETY: `image` was just destroyed.
        unsafe { dev.free_memory(memory, None) };
        return Err(vk_err("vkBindImageMemory", e));
    }
    Ok((image, memory, view_type))
}

fn prepare_graphics_storage_images(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    specs: &[StorageImageBindingSpec],
    inputs: &[Maxwell3dStorageImageInput<'_>],
    resident_views: &[(ShaderStage, u32, vk::ImageView)],
    host_flags: Mpf,
    transient: &mut DrawTransient,
) -> Res<Vec<(u32, vk::DescriptorImageInfo)>> {
    // TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) | STORAGE (0x8) = 0xB
    const IMG_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(0x0000_000B);
    // TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) = 0x3
    const STAGING_USAGE: BufUse = BufUse::from_raw(0x0000_0003);
    let mut seen_inputs = std::collections::BTreeSet::new();
    for input in inputs {
        if !seen_inputs.insert((input.stage.as_u8(), input.descriptor_binding)) {
            return Err(E::RecorderStateViolation("duplicate_storage_image_binding"));
        }
    }
    let ext_fmts = ctx.shader_storage_image_extended_formats_enabled();
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        if let Some(&(_, _, res_view)) = resident_views
            .iter()
            .find(|&&(st, bind, _)| st == spec.stage && bind == spec.descriptor_binding)
        {
            let info = vk::DescriptorImageInfo::default()
                .image_view(res_view)
                .image_layout(Lay::GENERAL);
            out.push((spec.descriptor_binding, info));
            continue;
        }
        let input = inputs
            .iter()
            .find(|i| i.stage == spec.stage && i.descriptor_binding == spec.descriptor_binding)
            .ok_or(E::RecorderStateViolation("missing_storage_image_binding"))?;
        if input.width == 0 || input.height == 0 || input.depth == 0 || input.array_layers == 0 {
            return Err(E::RecorderStateViolation("storage_image_zero_extent"));
        }
        let linear_fmt = storage_image_linear_vk_format(input.vk_format);
        let bpp = validate_storage_image_format_compat_with_caps(spec.format, linear_fmt, ext_fmts)
            .map_err(|_| E::UnsupportedPacket("unsupported_graphics_storage_image_format"))?;
        let expected_bytes = usize::try_from(input.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(input.height).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(input.depth).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(input.array_layers).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(bpp).ok()?))
            .ok_or(E::RecorderStateViolation("storage_image_size_overflow"))?;
        if input.pixels.len() != expected_bytes {
            return Err(E::RecorderStateViolation("storage_image_size_mismatch"));
        }
        let (image, memory, view_type) =
            create_graphics_storage_image_and_mem(ctx, input, linear_fmt, IMG_USAGE)?;
        let view_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: input.array_layers,
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(linear_fmt)
            .subresource_range(view_range);
        // SAFETY: `image` is bound to valid device memory on `dev`.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: View creation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        let writable = spec.writable && input.writable;
        let staging_len = u64::try_from(expected_bytes.max(4)).unwrap_or(4);
        let staging = match if writable {
            VkBufferEntry::create_readback(ctx, staging_len, STAGING_USAGE)
        } else {
            VkBufferEntry::create(ctx, staging_len, STAGING_USAGE, host_flags, true)
        } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Staging creation failed; roll back `view`, `image`, `memory`.
                unsafe { dev.destroy_image_view(view, None) };
                // SAFETY: `view` is destroyed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(e);
            }
        };
        let idx = transient.storage_images.len();
        transient
            .storage_images
            .push(TransientGraphicsStorageImage {
                binding: spec.descriptor_binding,
                writable: spec.writable && input.writable,
                width: input.width,
                height: input.height,
                depth: input.depth,
                array_layers: input.array_layers,
                byte_len: expected_bytes,
                image,
                memory,
                view,
                staging,
            });
        if let Some(entry) = transient.storage_images.get(idx) {
            entry.staging.write_host(ctx, input.pixels)?;
            let info = vk::DescriptorImageInfo::default()
                .image_view(entry.view)
                .image_layout(Lay::GENERAL);
            out.push((spec.descriptor_binding, info));
        }
    }
    Ok(out)
}

pub(super) fn record_storage_images_upload(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    storage_images: &[TransientGraphicsStorageImage],
) {
    // SHADER_READ (0x20) | SHADER_WRITE (0x40) = 0x60
    const SHADER_RW: Acc = Acc::from_raw(0x0000_0060);
    for si in storage_images {
        let layers = si.array_layers.max(1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let to_dst = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::empty())
            .dst_access_mask(Acc::TRANSFER_WRITE)
            .old_layout(Lay::UNDEFINED)
            .new_layout(Lay::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; transitions storage image layers to `TRANSFER_DST_OPTIMAL`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TOP_OF_PIPE,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
        }
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D {
                width: si.width,
                height: si.height,
                depth: si.depth.max(1),
            })];
        // SAFETY: `si.image` is in `TRANSFER_DST_OPTIMAL` and `si.staging` holds `si.byte_len`.
        unsafe {
            dev.cmd_copy_buffer_to_image(
                cb,
                si.staging.buffer,
                si.image,
                Lay::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        }
        let bar = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(SHADER_RW)
            .old_layout(Lay::TRANSFER_DST_OPTIMAL)
            .new_layout(Lay::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; transitions storage image to `GENERAL`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::ALL_GRAPHICS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &bar,
            );
        }
    }
}

pub(super) fn record_storage_images_readback(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    storage_images: &[TransientGraphicsStorageImage],
) {
    for si in storage_images {
        if !si.writable {
            continue;
        }
        let layers = si.array_layers.max(1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let to_src = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::SHADER_WRITE)
            .dst_access_mask(Acc::TRANSFER_READ)
            .old_layout(Lay::GENERAL)
            .new_layout(Lay::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; makes graphics shader image writes visible to transfer.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::ALL_GRAPHICS,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_src,
            );
        }
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D {
                width: si.width,
                height: si.height,
                depth: si.depth.max(1),
            })];
        // SAFETY: `si.image` is in `TRANSFER_SRC_OPTIMAL` and `si.staging` covers `si.byte_len`.
        unsafe {
            dev.cmd_copy_image_to_buffer(
                cb,
                si.image,
                Lay::TRANSFER_SRC_OPTIMAL,
                si.staging.buffer,
                &copy,
            );
        }
        let post_bar = [host_readback_buffer_barrier(
            si.staging.buffer,
            u64::try_from(si.byte_len).unwrap_or(u64::MAX),
        )];
        // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &post_bar,
                &[],
            );
        }
    }
}

pub(crate) fn validate_shared_ssbo_group_bounds(
    group_len: u64,
    members: &[(ShaderStage, u32, u64, u64)],
    min_ssbo_offset_align: u64,
) -> Res<()> {
    validate_shared_group_bounds(group_len, members, |_| min_ssbo_offset_align)
}

/// Like [`validate_shared_ssbo_group_bounds`], with an alignment for each binding.
pub(super) fn validate_shared_group_bounds(
    group_len: u64,
    members: &[(ShaderStage, u32, u64, u64)],
    offset_align: impl Fn(u32) -> u64,
) -> Res<()> {
    if group_len == 0 {
        return Err(E::RecorderStateViolation("shared_ssbo_group_empty"));
    }
    if members.is_empty() {
        return Err(E::RecorderStateViolation("shared_ssbo_group_no_members"));
    }
    if group_len > MAX_SSBO_BIND_RANGE {
        return Err(E::RecorderStateViolation("ssbo_range_overflow"));
    }
    for &(_, binding, offset, range) in members {
        if !offset.is_multiple_of(offset_align(binding).max(1)) {
            return Err(E::RecorderStateViolation("shared_ssbo_offset_unaligned"));
        }
        let end = offset
            .checked_add(range)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        if range == 0 || end > group_len {
            return Err(E::RecorderStateViolation("shared_ssbo_member_oob"));
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate pool or cache of the session"
)]
fn prepare_ssbo_descriptors_into(
    ctx: &VkHeadlessContext,
    specs: &[SsboBindingSpec],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    min_ssbo_offset_align: u64,
    host_flags: Mpf,
    arena: &mut UploadArena,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
    out: &mut Vec<(u32, vk::DescriptorBufferInfo)>,
) -> Res<bool> {
    let has_shared_ssbos = !shared_ssbos.is_empty();
    let mut all_persistent = !has_shared_ssbos;
    let mut shared_member_map: BTreeMap<(u8, u32), vk::DescriptorBufferInfo> = BTreeMap::new();
    for group in shared_ssbos {
        let group_len = u64::try_from(group.bytes.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        validate_shared_ssbo_group_bounds(group_len, group.members, min_ssbo_offset_align)?;
        let (vk_buf, base_offset) = if group.writable {
            let sb = VkBufferEntry::create_readback(ctx, group_len, BufUse::STORAGE_BUFFER)?;
            if let Err(e) = sb.write_host(ctx, group.bytes) {
                sb.destroy(ctx);
                return Err(e);
            }
            let vk_buf = sb.buffer;
            transient.ssbos.push((
                group.readback_binding,
                group.writable,
                group.bytes.len(),
                sb,
            ));
            (vk_buf, 0)
        } else {
            alloc_transient_buffer(
                ctx,
                arena,
                group.bytes,
                min_ssbo_offset_align,
                BufUse::STORAGE_BUFFER,
                host_flags,
                transient,
            )?
        };
        for &(stage, binding, offset, range) in group.members {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(vk_buf)
                .offset(base_offset.saturating_add(offset))
                .range(range);
            if shared_member_map
                .insert((stage.as_u8(), binding), info)
                .is_some()
            {
                return Err(E::RecorderStateViolation("duplicate_shared_ssbo_member"));
            }
        }
    }

    out.clear();
    if out.capacity() < specs.len() {
        out.reserve(specs.len().saturating_sub(out.len()));
    }
    for (spec_idx, spec) in specs.iter().enumerate() {
        if has_shared_ssbos
            && let Some(&info) =
                shared_member_map.get(&(spec.stage.as_u8(), spec.descriptor_binding))
        {
            out.push((spec.descriptor_binding, info));
            continue;
        }
        match resident_ssbos.resolve_resident_binding(
            ctx,
            spec.stage,
            spec.descriptor_binding,
            spec_idx,
            host_flags,
        )? {
            Some(ResolvedResidentSsbo::Buffer(buffer, offset_u64, len_u64)) => {
                let info = vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(offset_u64)
                    .range(len_u64);
                out.push((spec.descriptor_binding, info));
                continue;
            }
            Some(ResolvedResidentSsbo::Scratch(zeros)) => {
                all_persistent = false;
                let (buf, offset) = alloc_transient_buffer(
                    ctx,
                    arena,
                    zeros,
                    min_ssbo_offset_align,
                    BufUse::STORAGE_BUFFER,
                    host_flags,
                    transient,
                )?;
                let info = vk::DescriptorBufferInfo::default()
                    .buffer(buf)
                    .offset(offset)
                    .range(zeros.len() as u64);
                out.push((spec.descriptor_binding, info));
                continue;
            }
            None => {}
        }
        let (data, len_u64) =
            validate_ssbo_upload_slice(ssbos, spec.stage, spec.descriptor_binding)?;
        all_persistent = false;
        if !spec.writable {
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                arena,
                data,
                min_ssbo_offset_align,
                BufUse::STORAGE_BUFFER,
                host_flags,
                transient,
            )?;
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(offset)
                .range(len_u64);
            out.push((spec.descriptor_binding, info));
            continue;
        }
        let sb = VkBufferEntry::create_readback(ctx, len_u64, BufUse::STORAGE_BUFFER)?;
        if let Err(e) = sb.write_host(ctx, data) {
            sb.destroy(ctx);
            return Err(e);
        }
        let info = vk::DescriptorBufferInfo::default()
            .buffer(sb.buffer)
            .offset(0)
            .range(len_u64);
        transient
            .ssbos
            .push((spec.descriptor_binding, spec.writable, data.len(), sb));
        out.push((spec.descriptor_binding, info));
    }
    Ok(all_persistent)
}

pub(super) const UBO_UPLOAD_ALIGN: u64 = 256;
pub(super) const GEOMETRY_UPLOAD_ALIGN: u64 = 16;

pub(super) fn alloc_transient_buffer(
    ctx: &VkHeadlessContext,
    arena: &mut UploadArena,
    bytes: &[u8],
    align: u64,
    fallback_usage: BufUse,
    host_flags: Mpf,
    transient: &mut DrawTransient,
) -> Res<(vk::Buffer, u64)> {
    if let Some((buf, offset)) = arena.stage(ctx, bytes, align) {
        return Ok((buf, offset));
    }
    let len_u64 = u64::try_from(bytes.len())
        .map_err(|_| E::RecorderStateViolation("transient_buffer_size_overflow"))?;
    let entry = VkBufferEntry::create(ctx, len_u64, fallback_usage, host_flags, false)?;
    if let Err(e) = entry.write_host(ctx, bytes) {
        entry.destroy(ctx);
        return Err(e);
    }
    let buf = entry.buffer;
    transient.owned_buffers.push(entry);
    Ok((buf, 0))
}

pub(super) fn create_persistent_descriptor_pool(dev: &ash::Device) -> Res<vk::DescriptorPool> {
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(131_072),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(262_144),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .descriptor_count(131_072),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(131_072),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(262_144),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(32_768),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(81_920)
        .pool_sizes(&pool_sizes);
    // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
    unsafe { dev.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorPool", e))
}

pub(super) fn create_reusable_descriptor_pool(dev: &ash::Device) -> Res<vk::DescriptorPool> {
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .descriptor_count(16_384),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(16_384),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4096),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .descriptor_count(4096),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(4096),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(8192)
        .pool_sizes(&pool_sizes);
    // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
    unsafe { dev.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorPool", e))
}

pub(super) const MAX_DYNAMIC_UBOS: usize = 32;
/// Marks content ids handed out to textures without a guest key.
pub(super) const UNKEYED_ID_BIT: u64 = 1_u64 << 63;
pub(super) const MAX_POOLED_BUFFERS: usize = 8;
pub(super) const MAX_POOLED_IMAGES: usize = 16;

/// Compact 16-byte result of [`prepare_descriptors`]; its dynamic offsets (`..dyn_offset_count`)
/// live in place inside [`DescPrepScratch::dyn_offsets`], eliminating 4x 128-byte stack
/// zero-fill/memcpy operations per draw.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PreparedSet0 {
    pub(super) set: vk::DescriptorSet,
    pub(super) dyn_offset_count: u8,
    pub(super) allocated_from_reusable: bool,
    pub(super) allocated_from_persistent: bool,
    /// The persistent pool gave no set, and this one comes from another pool.
    pub(super) persistent_pool_refused: bool,
}

impl PreparedSet0 {
    #[inline]
    pub(super) fn dynamic_offsets<'a>(&self, scratch: &'a DescPrepScratch) -> &'a [u32] {
        let n = usize::from(self.dyn_offset_count);
        scratch.dyn_offsets.get(..n).unwrap_or(&scratch.dyn_offsets)
    }
}

fn push_dynamic_offset(
    offsets: &mut [u32; MAX_DYNAMIC_UBOS],
    count: &mut u8,
    offset: u64,
) -> Res<()> {
    let slot = offsets
        .get_mut(usize::from(*count))
        .ok_or(E::RecorderStateViolation("dynamic_ubo_count_overflow"))?;
    *slot = u32::try_from(offset)
        .map_err(|_| E::RecorderStateViolation("dynamic_ubo_offset_overflow"))?;
    *count = count.saturating_add(1);
    Ok(())
}

type BufferKey = (u32, u64, u64, u64);
type ImageKey = (u32, u64, u64, i32);

fn buffer_key(&(binding, info): &(u32, vk::DescriptorBufferInfo)) -> BufferKey {
    (
        binding,
        vk::Handle::as_raw(info.buffer),
        info.offset,
        info.range,
    )
}

fn image_key(&(binding, info): &(u32, vk::DescriptorImageInfo)) -> ImageKey {
    (
        binding,
        vk::Handle::as_raw(info.image_view),
        vk::Handle::as_raw(info.sampler),
        info.image_layout.as_raw(),
    )
}

pub(super) const DESC_CACHE_MAX_BUFS: usize = 32;
const DESC_CACHE_MAX_IMGS: usize = 24;

#[derive(Clone, Copy, Eq)]
pub(super) struct DescSetCacheKey {
    set_layout_raw: u64,
    buf_len: u8,
    img_len: u8,
    buf_slots: [BufferKey; DESC_CACHE_MAX_BUFS],
    img_slots: [ImageKey; DESC_CACHE_MAX_IMGS],
}

impl PartialEq for DescSetCacheKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.set_layout_raw == other.set_layout_raw
            && self.bufs() == other.bufs()
            && self.imgs() == other.imgs()
    }
}

impl std::hash::Hash for DescSetCacheKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.set_layout_raw.hash(state);
        self.bufs().hash(state);
        self.imgs().hash(state);
    }
}

impl DescSetCacheKey {
    #[inline]
    fn bufs(&self) -> &[BufferKey] {
        let len = usize::from(self.buf_len);
        self.buf_slots.get(..len).unwrap_or(&self.buf_slots)
    }

    #[inline]
    fn imgs(&self) -> &[ImageKey] {
        let len = usize::from(self.img_len);
        self.img_slots.get(..len).unwrap_or(&self.img_slots)
    }

    #[cfg(test)]
    #[inline]
    fn matches_infos(
        &self,
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> bool {
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
        if self.set_layout_raw != vk::Handle::as_raw(set_layout)
            || usize::from(self.buf_len) != total_bufs
            || usize::from(self.img_len) != total_imgs
        {
            return false;
        }
        let ubo_len = buffer_infos.len();
        if let Some(ubo_slots) = self.buf_slots.get(..ubo_len) {
            for (slot, info) in ubo_slots.iter().zip(buffer_infos.iter()) {
                if *slot != buffer_key(info) {
                    return false;
                }
            }
        } else {
            return false;
        }
        if !ssbo_infos.is_empty() {
            if let Some(ssbo_slots) = self.buf_slots.get(ubo_len..total_bufs) {
                for (slot, info) in ssbo_slots.iter().zip(ssbo_infos.iter()) {
                    if *slot != buffer_key(info) {
                        return false;
                    }
                }
            } else {
                return false;
            }
        }
        let tex_len = image_infos.len();
        if let Some(tex_slots) = self.img_slots.get(..tex_len) {
            for (slot, info) in tex_slots.iter().zip(image_infos.iter()) {
                if *slot != image_key(info) {
                    return false;
                }
            }
        } else {
            return false;
        }
        if !storage_img_infos.is_empty() {
            if let Some(simg_slots) = self.img_slots.get(tex_len..total_imgs) {
                for (slot, info) in simg_slots.iter().zip(storage_img_infos.iter()) {
                    if *slot != image_key(info) {
                        return false;
                    }
                }
            } else {
                return false;
            }
        }
        true
    }

    #[inline]
    fn hash_infos(
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> u64 {
        use std::hash::Hasher;
        #[inline]
        fn hash_buf_slice(
            h: &mut crate::resident_surfaces::FxHasher,
            slice: &[(u32, vk::DescriptorBufferInfo)],
        ) {
            for &(binding, ref info) in slice {
                h.write_u64(u64::from(binding));
                h.write_u64(vk::Handle::as_raw(info.buffer));
                h.write_u64(info.offset);
                h.write_u64(info.range);
            }
        }
        #[inline]
        fn hash_img_slice(
            h: &mut crate::resident_surfaces::FxHasher,
            slice: &[(u32, vk::DescriptorImageInfo)],
        ) {
            for &(binding, ref info) in slice {
                let layout_bits = u64::from(info.image_layout.as_raw().cast_unsigned());
                h.write_u64(u64::from(binding) | layout_bits.wrapping_shl(32));
                h.write_u64(vk::Handle::as_raw(info.image_view));
                h.write_u64(vk::Handle::as_raw(info.sampler));
            }
        }
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len()) as u64;
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len()) as u64;
        let mut h = crate::resident_surfaces::FxHasher::default();
        h.write_u64(vk::Handle::as_raw(set_layout));
        h.write_u64(total_bufs | total_imgs.wrapping_shl(32));
        hash_buf_slice(&mut h, buffer_infos);
        if !ssbo_infos.is_empty() {
            hash_buf_slice(&mut h, ssbo_infos);
        }
        hash_img_slice(&mut h, image_infos);
        if !storage_img_infos.is_empty() {
            hash_img_slice(&mut h, storage_img_infos);
        }
        h.finish()
    }

    #[cfg(test)]
    fn from_infos(
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> Option<Self> {
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
        if total_bufs > DESC_CACHE_MAX_BUFS || total_imgs > DESC_CACHE_MAX_IMGS {
            return None;
        }
        let mut buf_slots = [(0u32, 0u64, 0u64, 0u64); DESC_CACHE_MAX_BUFS];
        for (slot, info) in buf_slots
            .iter_mut()
            .zip(buffer_infos.iter().chain(ssbo_infos))
        {
            *slot = buffer_key(info);
        }
        let mut img_slots = [(0u32, 0u64, 0u64, 0i32); DESC_CACHE_MAX_IMGS];
        for (slot, info) in img_slots
            .iter_mut()
            .zip(image_infos.iter().chain(storage_img_infos))
        {
            *slot = image_key(info);
        }
        Some(Self {
            set_layout_raw: vk::Handle::as_raw(set_layout),
            buf_len: u8::try_from(total_bufs).ok()?,
            img_len: u8::try_from(total_imgs).ok()?,
            buf_slots,
            img_slots,
        })
    }
}

use std::sync::atomic::{AtomicU64, Ordering};

static DESC_PERS_HIT: AtomicU64 = AtomicU64::new(0);
static DESC_PERS_MISS: AtomicU64 = AtomicU64::new(0);
static DESC_REUS_HIT: AtomicU64 = AtomicU64::new(0);
static DESC_REUS_MISS: AtomicU64 = AtomicU64::new(0);
static DESC_NP_ALLOW: AtomicU64 = AtomicU64::new(0);
static DESC_NP_SHAPE: AtomicU64 = AtomicU64::new(0);
static DESC_NP_UBO: AtomicU64 = AtomicU64::new(0);
static DESC_NP_UBO_NONDYN: AtomicU64 = AtomicU64::new(0);
static DESC_NP_UBO_RING: AtomicU64 = AtomicU64::new(0);
static DESC_NP_UBO_MAX_CBUFS: AtomicU64 = AtomicU64::new(0);
static DESC_NP_SSBO: AtomicU64 = AtomicU64::new(0);
static DESC_NP_SIMG: AtomicU64 = AtomicU64::new(0);
static DESC_NP_UBOCOPY: AtomicU64 = AtomicU64::new(0);
static DESC_NP_SHAPE_TEXEL: AtomicU64 = AtomicU64::new(0);
static DESC_NP_SHAPE_BUFS: AtomicU64 = AtomicU64::new(0);
static DESC_NP_SHAPE_IMGS: AtomicU64 = AtomicU64::new(0);

static DESC_PM_ROT: AtomicU64 = AtomicU64::new(0);
static DESC_PM_INV_SURF: AtomicU64 = AtomicU64::new(0);
static DESC_PM_INV_FB: AtomicU64 = AtomicU64::new(0);
static DESC_PM_INV_MC: AtomicU64 = AtomicU64::new(0);
static DESC_PM_INV_TEX: AtomicU64 = AtomicU64::new(0);
static DESC_PM_INV_GONE: AtomicU64 = AtomicU64::new(0);
static DESC_PM_COLD: AtomicU64 = AtomicU64::new(0);
static DESC_PM_TOMB: AtomicU64 = AtomicU64::new(0);
static DESC_PM_UBO: AtomicU64 = AtomicU64::new(0);
static DESC_PM_UBO_RG: AtomicU64 = AtomicU64::new(0);
static DESC_PM_SSBO: AtomicU64 = AtomicU64::new(0);
static DESC_PM_SSBO_OFF: AtomicU64 = AtomicU64::new(0);
static DESC_PM_IMG: AtomicU64 = AtomicU64::new(0);
static DESC_PM_MULTI: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn record_pers_rotate() {
    DESC_PM_ROT.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn record_pers_inv_surf(n: usize) {
    if n > 0 {
        DESC_PM_INV_SURF.fetch_add(n as u64, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn record_pers_inv_fb(n: usize) {
    if n > 0 {
        DESC_PM_INV_FB.fetch_add(n as u64, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn record_pers_inv_mc(n: usize) {
    if n > 0 {
        DESC_PM_INV_MC.fetch_add(n as u64, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn record_pers_inv_tex(n: usize) {
    if n > 0 {
        DESC_PM_INV_TEX.fetch_add(n as u64, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn record_pers_inv_gone(n: usize) {
    if n > 0 {
        DESC_PM_INV_GONE.fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// Returns persistent descriptor-cache rotation, invalidation, and miss-cause counters.
#[must_use]
pub fn global_desc_pm_diag() -> [u64; 14] {
    [
        DESC_PM_ROT.load(Ordering::Relaxed),
        DESC_PM_INV_SURF.load(Ordering::Relaxed),
        DESC_PM_INV_FB.load(Ordering::Relaxed),
        DESC_PM_INV_MC.load(Ordering::Relaxed),
        DESC_PM_INV_TEX.load(Ordering::Relaxed),
        DESC_PM_INV_GONE.load(Ordering::Relaxed),
        DESC_PM_COLD.load(Ordering::Relaxed),
        DESC_PM_TOMB.load(Ordering::Relaxed),
        DESC_PM_UBO.load(Ordering::Relaxed),
        DESC_PM_UBO_RG.load(Ordering::Relaxed),
        DESC_PM_SSBO.load(Ordering::Relaxed),
        DESC_PM_SSBO_OFF.load(Ordering::Relaxed),
        DESC_PM_IMG.load(Ordering::Relaxed),
        DESC_PM_MULTI.load(Ordering::Relaxed),
    ]
}

/// Returns global set 0 descriptor-set cache hit/miss and non-persistent reason counters.
#[must_use]
pub fn global_desc_diag() -> [u64; 13] {
    [
        DESC_PERS_HIT.load(Ordering::Relaxed),
        DESC_PERS_MISS.load(Ordering::Relaxed),
        DESC_REUS_HIT.load(Ordering::Relaxed),
        DESC_REUS_MISS.load(Ordering::Relaxed),
        DESC_NP_ALLOW.load(Ordering::Relaxed),
        DESC_NP_SHAPE.load(Ordering::Relaxed),
        DESC_NP_UBO.load(Ordering::Relaxed),
        DESC_NP_SSBO.load(Ordering::Relaxed),
        DESC_NP_SIMG.load(Ordering::Relaxed),
        DESC_NP_UBOCOPY.load(Ordering::Relaxed),
        DESC_NP_SHAPE_TEXEL.load(Ordering::Relaxed),
        DESC_NP_SHAPE_BUFS.load(Ordering::Relaxed),
        DESC_NP_SHAPE_IMGS.load(Ordering::Relaxed),
    ]
}

/// Returns `(non_dynamic_ubo_pipeline, ubo_ring_fallback, max_cbufs_in_nondyn)` breakdown of `DESC_NP_UBO`.
#[must_use]
pub fn global_desc_ubo_np_split() -> (u64, u64, u64) {
    (
        DESC_NP_UBO_NONDYN.load(Ordering::Relaxed),
        DESC_NP_UBO_RING.load(Ordering::Relaxed),
        DESC_NP_UBO_MAX_CBUFS.load(Ordering::Relaxed),
    )
}

struct DescSetSlabEntry {
    hash: u64,
    set_layout_raw: u64,
    set: vk::DescriptorSet,
    buf_start: u32,
    img_start: u32,
    buf_len: u8,
    img_len: u8,
    next: Option<u32>,
}

#[derive(Default)]
struct LocalDescPersHits(u64);

impl LocalDescPersHits {
    #[inline]
    fn bump(&mut self) {
        self.0 = self.0.wrapping_add(1);
        if self.0 & 63 == 0 {
            DESC_PERS_HIT.fetch_add(64, Ordering::Relaxed);
        }
    }
}

impl Drop for LocalDescPersHits {
    fn drop(&mut self) {
        let rem = self.0 & 63;
        if rem != 0 {
            DESC_PERS_HIT.fetch_add(rem, Ordering::Relaxed);
        }
    }
}

/// Zero-copy set 0 descriptor-set cache: hashes and validates directly against raw descriptor
/// info slices on hits, storing only the active buffer/image descriptor keys in flat arenas so
/// each slab entry is 40 bytes instead of 1.6 KiB.
pub(super) struct DescSetCache {
    slab: Vec<DescSetSlabEntry>,
    buf_pool: Vec<BufferKey>,
    img_pool: Vec<ImageKey>,
    buckets: FxHashMap<u64, u32>,
    /// 512-slot (`8 KiB`) direct-mapped L1 hash table `(hash, slab_idx + 1)` fronting `buckets`
    /// to avoid hashbrown double-hashing and control-byte probing on hot hits.
    fast_l1: Box<[(u64, u32)]>,
    /// 1-slot L0 last-hit slab index stored as `idx + 1` (`0` = empty); avoids 3 wasted
    /// `matches_entry` scans before `fast_l1` when consecutive draws switch materials.
    last_idx_plus1: u32,
    local_pers_hits: LocalDescPersHits,
    /// Raw Vulkan handles (`VkBuffer`, `VkImageView`, `VkSampler`) referenced by cached sets so
    /// persistent cross-frame caches only retire when a referenced handle is actually destroyed.
    referenced_handles: FxHashSet<u64>,
    /// Reverse index from raw Vulkan handle to slab indices referencing it for O(1) selective
    /// tombstoning without wiping unrelated live descriptor sets.
    handle_to_entries: FxHashMap<u64, Vec<u32>>,
    /// Most recently inserted slab index per `set_layout_raw` (updated on insert only; used for
    /// zero-hit-cost persistent miss diagnostics).
    last_by_layout: FxHashMap<u64, u32>,
    /// Monotonic generation bumped on every [`Self::clear`] (pool reset/rotation), allowing
    /// pipeline-cached fixed dynamic-UBO sets to validate in O(1).
    clear_gen: u64,
}

impl Default for DescSetCache {
    fn default() -> Self {
        Self {
            slab: Vec::new(),
            buf_pool: Vec::new(),
            img_pool: Vec::new(),
            buckets: FxHashMap::default(),
            fast_l1: vec![(0, 0); DESC_FAST_L1_SLOTS].into_boxed_slice(),
            last_idx_plus1: 0,
            local_pers_hits: LocalDescPersHits::default(),
            referenced_handles: FxHashSet::default(),
            handle_to_entries: FxHashMap::default(),
            last_by_layout: FxHashMap::default(),
            clear_gen: 1,
        }
    }
}

impl DescSetCache {
    pub(super) fn clear(&mut self) {
        self.slab.clear();
        self.buf_pool.clear();
        self.img_pool.clear();
        self.buckets.clear();
        self.fast_l1.fill((0, 0));
        self.last_idx_plus1 = 0;
        self.referenced_handles.clear();
        self.handle_to_entries.clear();
        self.last_by_layout.clear();
        self.clear_gen = self.clear_gen.wrapping_add(1).max(1);
    }

    #[inline]
    pub(super) const fn clear_gen(&self) -> u64 {
        self.clear_gen
    }

    #[inline]
    fn push_recent(&mut self, idx: usize) {
        if let Some(tag) = u32::try_from(idx).ok().and_then(|v| v.checked_add(1)) {
            self.last_idx_plus1 = tag;
        }
    }

    #[inline]
    pub(super) fn bump_pers_hit(&mut self) {
        self.local_pers_hits.bump();
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.slab.is_empty()
    }

    /// Selectively tombstones only the cached descriptor sets that reference any handle in
    /// `handles`, leaving all unrelated live sets intact.
    pub(super) fn invalidate_handles(&mut self, handles: impl IntoIterator<Item = u64>) -> usize {
        if self.referenced_handles.is_empty() {
            return 0;
        }
        let mut removed = 0_usize;
        for raw in handles {
            if raw != 0
                && self.referenced_handles.remove(&raw)
                && let Some(indices) = self.handle_to_entries.remove(&raw)
            {
                for idx_u32 in indices {
                    let idx = idx_u32 as usize;
                    if let Some(entry) = self.slab.get_mut(idx)
                        && entry.set != vk::DescriptorSet::null()
                    {
                        entry.set = vk::DescriptorSet::null();
                        removed = removed.saturating_add(1);
                        let tag = idx_u32.saturating_add(1);
                        if self.last_idx_plus1 == tag {
                            self.last_idx_plus1 = 0;
                        }
                    }
                }
            }
        }
        if removed > 0 {
            self.clear_gen = self.clear_gen.wrapping_add(1).max(1);
        }
        removed
    }

    #[inline]
    fn matches_entry(
        buf_pool: &[BufferKey],
        img_pool: &[ImageKey],
        entry: &DescSetSlabEntry,
        set_layout_raw: u64,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> bool {
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
        if entry.set_layout_raw != set_layout_raw
            || usize::from(entry.buf_len) != total_bufs
            || usize::from(entry.img_len) != total_imgs
        {
            return false;
        }
        let i0 = entry.img_start as usize;
        let tex_len = image_infos.len();
        if tex_len > 0 {
            let Some(tex_slots) = img_pool.get(i0..i0.saturating_add(tex_len)) else {
                return false;
            };
            for (slot, info) in tex_slots.iter().zip(image_infos.iter()) {
                if *slot != image_key(info) {
                    return false;
                }
            }
        }
        if !storage_img_infos.is_empty() {
            let si0 = i0.saturating_add(tex_len);
            let Some(simg_slots) = img_pool.get(si0..i0.saturating_add(total_imgs)) else {
                return false;
            };
            for (slot, info) in simg_slots.iter().zip(storage_img_infos.iter()) {
                if *slot != image_key(info) {
                    return false;
                }
            }
        }
        let b0 = entry.buf_start as usize;
        let ubo_len = buffer_infos.len();
        if !ssbo_infos.is_empty() {
            let s0 = b0.saturating_add(ubo_len);
            let Some(ssbo_slots) = buf_pool.get(s0..b0.saturating_add(total_bufs)) else {
                return false;
            };
            for (slot, info) in ssbo_slots.iter().zip(ssbo_infos.iter()) {
                if *slot != buffer_key(info) {
                    return false;
                }
            }
        }
        if ubo_len > 0 {
            let Some(ubo_slots) = buf_pool.get(b0..b0.saturating_add(ubo_len)) else {
                return false;
            };
            for (slot, info) in ubo_slots.iter().zip(buffer_infos.iter()) {
                if *slot != buffer_key(info) {
                    return false;
                }
            }
        }
        true
    }

    /// Checks the 1-slot L0 last-hit before computing a hash; on miss returns `Err(hash)` so
    /// [`Self::insert_from_infos`] can reuse the computed hash directly.
    #[inline]
    pub(super) fn get_hit_or_compute_hash(
        &mut self,
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> Result<vk::DescriptorSet, u64> {
        let set_layout_raw = vk::Handle::as_raw(set_layout);
        if self.last_idx_plus1 != 0 {
            let idx = (self.last_idx_plus1 - 1) as usize;
            if let Some(entry) = self.slab.get(idx)
                && entry.set != vk::DescriptorSet::null()
                && Self::matches_entry(
                    &self.buf_pool,
                    &self.img_pool,
                    entry,
                    set_layout_raw,
                    buffer_infos,
                    ssbo_infos,
                    image_infos,
                    storage_img_infos,
                )
            {
                return Ok(entry.set);
            }
        }
        let hash = DescSetCacheKey::hash_infos(
            set_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            storage_img_infos,
        );
        let l1_slot = (hash as usize) & DESC_FAST_L1_MASK;
        let (l1_hash, l1_tag) = self.fast_l1[l1_slot];
        if l1_tag != 0 && l1_hash == hash {
            let idx = (l1_tag - 1) as usize;
            if let Some(entry) = self.slab.get(idx)
                && entry.set != vk::DescriptorSet::null()
                && Self::matches_entry(
                    &self.buf_pool,
                    &self.img_pool,
                    entry,
                    set_layout_raw,
                    buffer_infos,
                    ssbo_infos,
                    image_infos,
                    storage_img_infos,
                )
            {
                let set = entry.set;
                self.push_recent(idx);
                return Ok(set);
            }
        }
        let mut cur = self.buckets.get(&hash).copied();
        while let Some(idx_u32) = cur {
            let idx = idx_u32 as usize;
            let Some(entry) = self.slab.get(idx) else {
                break;
            };
            if entry.set != vk::DescriptorSet::null()
                && entry.hash == hash
                && Self::matches_entry(
                    &self.buf_pool,
                    &self.img_pool,
                    entry,
                    set_layout_raw,
                    buffer_infos,
                    ssbo_infos,
                    image_infos,
                    storage_img_infos,
                )
            {
                let set = entry.set;
                self.fast_l1[l1_slot] = (hash, idx_u32.saturating_add(1));
                self.push_recent(idx);
                return Ok(set);
            }
            cur = entry.next;
        }
        Err(hash)
    }

    #[cfg(test)]
    #[inline]
    fn get_hit(
        &mut self,
        hash: u64,
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> Option<vk::DescriptorSet> {
        let _ = hash;
        self.get_hit_or_compute_hash(
            set_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            storage_img_infos,
        )
        .ok()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "inserts a newly allocated set 0 descriptor set keyed by its raw descriptor info slices"
    )]
    pub(super) fn insert_from_infos(
        &mut self,
        hash: u64,
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
        set: vk::DescriptorSet,
    ) {
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
        if total_bufs > DESC_CACHE_MAX_BUFS || total_imgs > DESC_CACHE_MAX_IMGS {
            return;
        }
        let (Ok(buf_len), Ok(img_len)) = (u8::try_from(total_bufs), u8::try_from(total_imgs))
        else {
            return;
        };
        let (Ok(idx_u32), Ok(buf_start), Ok(img_start)) = (
            u32::try_from(self.slab.len()),
            u32::try_from(self.buf_pool.len()),
            u32::try_from(self.img_pool.len()),
        ) else {
            return;
        };
        self.buf_pool
            .extend(buffer_infos.iter().chain(ssbo_infos).map(buffer_key));
        self.img_pool
            .extend(image_infos.iter().chain(storage_img_infos).map(image_key));
        let prev_head = self.buckets.insert(hash, idx_u32);
        let idx = self.slab.len();
        self.fast_l1[(hash as usize) & DESC_FAST_L1_MASK] = (hash, idx_u32.saturating_add(1));
        self.slab.push(DescSetSlabEntry {
            hash,
            set_layout_raw: vk::Handle::as_raw(set_layout),
            set,
            buf_start,
            img_start,
            buf_len,
            img_len,
            next: prev_head,
        });
        self.last_by_layout
            .insert(vk::Handle::as_raw(set_layout), idx_u32);
        self.push_recent(idx);
    }

    /// Attributes a persistent cache miss against the last inserted entry with the same layout.
    fn record_pers_miss_reason(
        &self,
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) {
        let layout_raw = vk::Handle::as_raw(set_layout);
        let Some(&prev_idx_u32) = self.last_by_layout.get(&layout_raw) else {
            DESC_PM_COLD.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let Some(entry) = self.slab.get(prev_idx_u32 as usize) else {
            DESC_PM_COLD.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let ubo_len = buffer_infos.len();
        let ssbo_len = ssbo_infos.len();
        let total_bufs = ubo_len.saturating_add(ssbo_len);
        let tex_len = image_infos.len();
        let total_imgs = tex_len.saturating_add(storage_img_infos.len());
        if usize::from(entry.buf_len) != total_bufs || usize::from(entry.img_len) != total_imgs {
            DESC_PM_MULTI.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let b0 = entry.buf_start as usize;
        let i0 = entry.img_start as usize;
        let mut ubo_diff = false;
        let mut ubo_buf_same = true;
        if let Some(ubo_slots) = self.buf_pool.get(b0..b0.saturating_add(ubo_len)) {
            for (slot, info) in ubo_slots.iter().zip(buffer_infos.iter()) {
                let key = buffer_key(info);
                if *slot != key {
                    ubo_diff = true;
                    if slot.0 != key.0 || slot.1 != key.1 {
                        ubo_buf_same = false;
                    }
                }
            }
        } else {
            ubo_diff = true;
            ubo_buf_same = false;
        }
        let mut ssbo_diff = false;
        let mut ssbo_buf_same = true;
        if let Some(ssbo_slots) = self
            .buf_pool
            .get(b0.saturating_add(ubo_len)..b0.saturating_add(total_bufs))
        {
            for (slot, info) in ssbo_slots.iter().zip(ssbo_infos.iter()) {
                let key = buffer_key(info);
                if *slot != key {
                    ssbo_diff = true;
                    if slot.0 != key.0 || slot.1 != key.1 {
                        ssbo_buf_same = false;
                    }
                }
            }
        } else {
            ssbo_diff = true;
            ssbo_buf_same = false;
        }
        let mut img_diff = false;
        if let Some(tex_slots) = self.img_pool.get(i0..i0.saturating_add(tex_len)) {
            for (slot, info) in tex_slots.iter().zip(image_infos.iter()) {
                if *slot != image_key(info) {
                    img_diff = true;
                }
            }
        } else {
            img_diff = true;
        }
        if !img_diff && !storage_img_infos.is_empty() {
            if let Some(simg_slots) = self
                .img_pool
                .get(i0.saturating_add(tex_len)..i0.saturating_add(total_imgs))
            {
                for (slot, info) in simg_slots.iter().zip(storage_img_infos.iter()) {
                    if *slot != image_key(info) {
                        img_diff = true;
                    }
                }
            } else {
                img_diff = true;
            }
        }
        match (ubo_diff, ssbo_diff, img_diff) {
            (false, false, false) => {
                DESC_PM_TOMB.fetch_add(1, Ordering::Relaxed);
            }
            (true, false, false) => {
                DESC_PM_UBO.fetch_add(1, Ordering::Relaxed);
                if ubo_buf_same {
                    DESC_PM_UBO_RG.fetch_add(1, Ordering::Relaxed);
                }
            }
            (false, true, false) => {
                DESC_PM_SSBO.fetch_add(1, Ordering::Relaxed);
                if ssbo_buf_same {
                    DESC_PM_SSBO_OFF.fetch_add(1, Ordering::Relaxed);
                }
            }
            (false, false, true) => {
                DESC_PM_IMG.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                DESC_PM_MULTI.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Like [`Self::insert_from_infos`], also recording all non-ring buffer, image-view, and
    /// sampler raw handles in `referenced_handles` for exact persistent-cache invalidation.
    #[expect(
        clippy::too_many_arguments,
        reason = "inserts a persistent set 0 descriptor set and records its referenced Vulkan handles"
    )]
    pub(super) fn insert_from_infos_tracking(
        &mut self,
        hash: u64,
        set_layout: vk::DescriptorSetLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
        ubo_ring_buf: vk::Buffer,
        set: vk::DescriptorSet,
    ) {
        let before = self.slab.len();
        self.insert_from_infos(
            hash,
            set_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            storage_img_infos,
            set,
        );
        if self.slab.len() == before {
            return;
        }
        let Ok(slab_idx) = u32::try_from(before) else {
            return;
        };
        let ring_raw = vk::Handle::as_raw(ubo_ring_buf);
        let mut track = |raw: u64| {
            self.referenced_handles.insert(raw);
            let list = self.handle_to_entries.entry(raw).or_default();
            if list.last().copied() != Some(slab_idx) {
                list.push(slab_idx);
            }
        };
        for &(_, ref info) in buffer_infos.iter().chain(ssbo_infos) {
            let raw = vk::Handle::as_raw(info.buffer);
            if raw != 0 && raw != ring_raw {
                track(raw);
            }
        }
        for &(_, ref info) in image_infos.iter().chain(storage_img_infos) {
            let v_raw = vk::Handle::as_raw(info.image_view);
            if v_raw != 0 {
                track(v_raw);
            }
            let s_raw = vk::Handle::as_raw(info.sampler);
            if s_raw != 0 {
                track(s_raw);
            }
        }
    }
}

/// Out-of-line miss/upload helper for [`prepare_descriptors`], keeping the hot `UniformKeepCache`
/// hit loop tiny so it stays inside the CPU µop cache without register spills.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "UBO staging helper receives the caller's ring, cache, arena, and transient state"
)]
fn stage_or_alloc_cbuf_miss(
    ctx: &VkHeadlessContext,
    arena: &mut UploadArena,
    ring: &mut UboRingBuffer,
    cache: &mut UniformKeepCache,
    ring_buf: &mut vk::Buffer,
    min_dyn_reuse: &mut u64,
    min_static_reuse: &mut u64,
    all_ubos_persistent: &mut bool,
    transient: &mut DrawTransient,
    data: &[u8],
    upload_usize: usize,
    cbuf_id: u64,
    binding_idx: usize,
    miss_set: Option<(usize, u32, bool)>,
    cbuf_align: u64,
    safe_ends: (u64, u64),
    host_flags: Mpf,
) -> Res<(vk::Buffer, u64)> {
    let upload_slice = data
        .get(..upload_usize)
        .ok_or(E::RecorderStateViolation("cbuf_buffer_too_small"))?;
    let staged = if miss_set.is_some_and(|(_, _, promote)| promote) {
        ring.stage_static_ubo_no_reuse(ctx, upload_slice, cbuf_align, safe_ends.1)
            .or_else(|| ring.stage_ubo_no_reuse(ctx, upload_slice, cbuf_align, safe_ends.0))
    } else {
        ring.stage_ubo_no_reuse(ctx, upload_slice, cbuf_align, safe_ends.0)
    };
    if let Some((b, off, pos_abs)) = staged {
        *ring_buf = b;
        fold_ubo_reuse(pos_abs, min_dyn_reuse, min_static_reuse);
        if let Some((set_idx, ulen, _)) = miss_set {
            cache.insert_at_set_after_miss_for_binding(binding_idx, set_idx, cbuf_id, ulen, pos_abs);
        }
        return Ok((b, off));
    }
    *all_ubos_persistent = false;
    alloc_transient_buffer(
        ctx,
        arena,
        upload_slice,
        cbuf_align,
        BufUse::UNIFORM_BUFFER.bitor(BufUse::STORAGE_BUFFER),
        host_flags,
        transient,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set preparation helper receives UBO, SSBO, shared-SSBO, texture, and storage image inputs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "prepares each binding kind of descriptor set 0 in binding order"
)]
pub(super) fn prepare_descriptors(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    cbufs: CbufSlices<'_>,
    cbuf_ids: &[u64],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    storage_images: &[Maxwell3dStorageImageInput<'_>],
    resident_storage_views: &[(ShaderStage, u32, vk::ImageView)],
    bound_textures: &BoundTextureMap,
    max_uniform_buffer_range: u32,
    ubo_offset_align: u64,
    min_ssbo_offset_align: u64,
    arena: &mut UploadArena,
    mut ubo_ring: Option<(&mut UboRingBuffer, (u64, u64))>,
    reusable_pool: vk::DescriptorPool,
    persistent_pool: vk::DescriptorPool,
    allow_persistent_desc: bool,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
    mut uniform_keep_cache: Option<&mut UniformKeepCache>,
    mut desc_set_cache: Option<&mut DescSetCache>,
    mut persistent_desc_cache: Option<&mut DescSetCache>,
    perf: Option<&Vk3dPerfAtomics>,
    mut ubo_gpu_copies: Option<&mut Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>>,
    indirect_ubo_patch: Option<(vk::Buffer, u64, &[(ShaderStage, u32, u64)])>,
    prep_scratch: &mut DescPrepScratch,
) -> Res<Option<PreparedSet0>> {
    let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
    let t_cb = timing_on.then(Instant::now);
    if pipe.cbuf_bindings.is_empty()
        && pipe.ssbo_bindings.is_empty()
        && pipe.tex2d_bindings.is_empty()
        && pipe.storage_image_bindings.is_empty()
    {
        return Ok(None);
    }
    let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    let use_dynamic_ubos = pipe.use_dynamic_ubos;
    let cbuf_align = ubo_offset_align.max(min_ssbo_offset_align);
    let mut dyn_offset_count = 0u8;
    let mut all_ubos_persistent = use_dynamic_ubos || pipe.cbuf_bindings.is_empty();

    let has_resident_ubos = resident_ssbos.has_resident_ubos();
    let has_indirect_ubo_patches =
        indirect_ubo_patch.is_some_and(|(_, _, patches)| !patches.is_empty());

    // Ultra-fast O(1) path for fixed-size dynamic-UBO pipelines (`fixed_dynamic_set0_fast`,
    // covering both bindless-heap UBO-only pipelines and pipelines with up to 8 resident SSBOs
    // and 8 sampled textures): skips `DescriptorBufferInfo`/`DescriptorImageInfo` construction,
    // `DescSetCache::hash_infos`, and hash-table probing when set 0 bindings match the cached set.
    if pipe.fixed_dynamic_set0_fast
        && allow_persistent_desc
        && cbufs.len() == pipe.cbuf_bindings.len()
        && !has_resident_ubos
        && !has_indirect_ubo_patches
        && shared_ssbos.is_empty()
        && ssbos.is_empty()
        && storage_images.is_empty()
        && persistent_pool != vk::DescriptorPool::null()
        && ubo_gpu_copies.as_deref().is_none_or(Vec::is_empty)
        && let (Some((ring, safe_end_abs)), Some(cache), Some(pdesc)) = (
            ubo_ring.as_mut(),
            uniform_keep_cache.as_deref_mut(),
            persistent_desc_cache.as_deref_mut(),
        )
    {
        let ring_buf = ring.vk_buffer();
        let ring_raw = vk::Handle::as_raw(ring_buf);
        let p_gen = pdesc.clear_gen();
        let mut fast_hit_set = vk::DescriptorSet::null();
        if ring_raw != 0
            && ring.head_abs().saturating_add(pipe.fixed_ring_max_stage_bytes) <= safe_end_abs.0
        {
            if pipe.fixed_dynamic_ubo_only {
                let cached_set_raw = pipe.fixed_ring_set_raw.load(Ordering::Relaxed);
                if cached_set_raw != 0
                    && pipe.fixed_ring_buf_raw.load(Ordering::Relaxed) == ring_raw
                    && pipe.fixed_ring_gen.load(Ordering::Relaxed) == p_gen
                {
                    fast_hit_set = vk::Handle::from_raw(cached_set_raw);
                }
            } else {
                let mut cur_whole_ranges = [0u32; PIPE_SET0_MAX_WHOLE_UBOS];
                let mut cur_whole_len = 0usize;
                let mut whole_ok = true;
                if pipe.has_whole_buffer_cbuf {
                    for (i, spec) in pipe.cbuf_bindings.iter().enumerate() {
                        if spec.whole_buffer {
                            if cbufs.stage_slot(i) != Some((spec.stage, spec.slot)) {
                                whole_ok = false;
                                break;
                            }
                            let Some(data_len) = cbufs.len_at(i) else {
                                whole_ok = false;
                                break;
                            };
                            let Ok(range_u32) = u32::try_from(spec.bound_bytes(data_len)) else {
                                whole_ok = false;
                                break;
                            };
                            let Some(dst) = cur_whole_ranges.get_mut(cur_whole_len) else {
                                whole_ok = false;
                                break;
                            };
                            *dst = range_u32;
                            cur_whole_len += 1;
                        }
                    }
                }
                let layout_raw = vk::Handle::as_raw(pipe.descriptor_set_layout);
                let slot_idx = pipe_set0_slot(layout_raw);
                if whole_ok && let Some(ways) = prep_scratch.pipe_set0_hot.get_mut(slot_idx) {
                    let n_ssbos = pipe.ssbo_bindings.len();
                    let n_imgs = pipe.tex2d_bindings.len();
                    let cur_tex_gen = bound_textures.mut_gen();
                    let cur_ssbo_gen = resident_ssbos.draw_ssbo_gen();
                    let mut meta_mask = 0u8;
                    let mut fast_way: Option<usize> = None;
                    for (w, entry) in ways.iter().enumerate() {
                        if entry.set != vk::DescriptorSet::null()
                            && entry.set_layout_raw == layout_raw
                            && entry.clear_gen == p_gen
                            && entry.ring_buf_raw == ring_raw
                            && usize::from(entry.whole_ubo_len) == cur_whole_len
                            && usize::from(entry.ssbo_len) == n_ssbos
                            && usize::from(entry.img_len) == n_imgs
                            && entry.whole_ubo_ranges[..cur_whole_len]
                                == cur_whole_ranges[..cur_whole_len]
                        {
                            if (n_ssbos == 0
                                || (cur_ssbo_gen != 0 && entry.ssbo_gen == cur_ssbo_gen))
                                && (n_imgs == 0 || entry.tex_gen == cur_tex_gen)
                            {
                                fast_hit_set = entry.set;
                                fast_way = Some(w);
                                break;
                            }
                            meta_mask |= 1u8 << w;
                        }
                    }
                    if let Some(w) = fast_way {
                        if w > 0 {
                            ways[..=w].rotate_right(1);
                        }
                    } else if meta_mask != 0
                        && let Some(cold_ways) = prep_scratch.pipe_set0_cold.get(slot_idx)
                    {
                        let mut cur_img_keys = [(0u32, 0u64, 0u64, 0i32); PIPE_SET0_MAX_IMGS];
                        let mut imgs_resolved = n_imgs == 0;
                        let mut imgs_valid = true;
                        let mut cur_ssbo_keys = [(0u32, 0u64, 0u64, 0u64); PIPE_SET0_MAX_SSBOS];
                        let mut ssbos_resolved = n_ssbos == 0;
                        let mut ssbos_valid = true;
                        let mut hit_way: Option<usize> = None;

                        for w in 0..PIPE_SET0_CACHE_WAYS {
                            if (meta_mask & (1u8 << w)) == 0 {
                                continue;
                            }
                            let entry = &mut ways[w];
                            let cold = &cold_ways[usize::from(entry.cold_idx)];
                            let tex_ok = if n_imgs == 0 || entry.tex_gen == cur_tex_gen {
                                true
                            } else {
                                if !imgs_resolved {
                                    imgs_resolved = true;
                                    for (dst, spec) in cur_img_keys
                                        .iter_mut()
                                        .zip(pipe.tex2d_bindings.iter())
                                    {
                                        if let Some(tex) =
                                            bound_textures.get(&(spec.stage.as_u8(), spec.slot))
                                        {
                                            *dst = (
                                                spec.descriptor_binding,
                                                vk::Handle::as_raw(tex.view),
                                                vk::Handle::as_raw(tex.sampler),
                                                tex.layout.as_raw(),
                                            );
                                        } else {
                                            imgs_valid = false;
                                            break;
                                        }
                                    }
                                }
                                if !imgs_valid {
                                    break;
                                }
                                let eq = cold.img_keys[..n_imgs] == cur_img_keys[..n_imgs];
                                if eq {
                                    entry.tex_gen = cur_tex_gen;
                                }
                                eq
                            };
                            if !tex_ok {
                                continue;
                            }
                            let ssbo_ok = if n_ssbos == 0
                                || (cur_ssbo_gen != 0 && entry.ssbo_gen == cur_ssbo_gen)
                            {
                                true
                            } else {
                                if !ssbos_resolved {
                                    ssbos_resolved = true;
                                    for (spec_idx, (dst, spec)) in cur_ssbo_keys
                                        .iter_mut()
                                        .zip(pipe.ssbo_bindings.iter())
                                        .enumerate()
                                    {
                                        match resident_ssbos.resolve_resident_binding(
                                            ctx,
                                            spec.stage,
                                            spec.descriptor_binding,
                                            spec_idx,
                                            host_flags,
                                        ) {
                                            Ok(Some(ResolvedResidentSsbo::Buffer(buf, off, len))) => {
                                                *dst = (
                                                    spec.descriptor_binding,
                                                    vk::Handle::as_raw(buf),
                                                    off,
                                                    len,
                                                );
                                            }
                                            _ => {
                                                ssbos_valid = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if !ssbos_valid {
                                    break;
                                }
                                let eq = cold.ssbo_keys[..n_ssbos] == cur_ssbo_keys[..n_ssbos];
                                if eq && cur_ssbo_gen != 0 {
                                    entry.ssbo_gen = cur_ssbo_gen;
                                }
                                eq
                            };
                            if ssbo_ok {
                                fast_hit_set = entry.set;
                                hit_way = Some(w);
                                break;
                            }
                        }
                        if let Some(w) = hit_way
                            && w > 0
                        {
                            ways[..=w].rotate_right(1);
                        }
                    }
                }
            }
        }
        if fast_hit_set != vk::DescriptorSet::null() {
            let n_cbufs = pipe.cbuf_bindings.len();
            let set_raw = vk::Handle::as_raw(fast_hit_set);
            let layout_raw = vk::Handle::as_raw(pipe.descriptor_set_layout);
            let cache_gen = cache.clear_gen();
            let ring_head = ring.head_abs();
            let static_head = ring.static_head_abs();
            // Direct-mapped 512-slot L0 UBO shortcut indexed by `set_raw` (~155 KiB in L2):
            // O(1) 1-slot check avoiding `UniformKeepCache` probes across alternating materials.
            let l0_idx = usize::try_from(set_raw.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55)
                .unwrap_or(0)
                & FAST_SET0_L0_MASK;
            let mut l0_partial_ok = false;
            if n_cbufs > 0 && n_cbufs <= 16 && cbuf_ids.len() >= n_cbufs {
                let slot = &prep_scratch.fast_set0_l0[l0_idx];
                if slot.set_raw == set_raw
                    && slot.layout_raw == layout_raw
                    && slot.ring_buf_raw == ring_raw
                    && slot.clear_gen == cache_gen
                    && usize::from(slot.cbuf_count) == n_cbufs
                    && slot.is_within_reuse_windows(ring_head, static_head)
                {
                    l0_partial_ok = true;
                    if slot.all_ids_nonzero && slot.cbuf_ids[..n_cbufs] == cbuf_ids[..n_cbufs] {
                        let mut meta_match = true;
                        match cbufs {
                            CbufSlices::Owned(owned) => {
                                for (i, (spec, (s, sl, data))) in
                                    pipe.cbuf_bindings.iter().zip(owned.iter()).enumerate()
                                {
                                    if *s != spec.stage
                                        || *sl != spec.slot
                                        || data.len() != slot.cbuf_lens[i] as usize
                                    {
                                        meta_match = false;
                                        break;
                                    }
                                }
                            }
                            CbufSlices::Raw(raw) => {
                                for (i, (spec, &(s, sl, data))) in
                                    pipe.cbuf_bindings.iter().zip(raw.iter()).enumerate()
                                {
                                    if s != spec.stage
                                        || sl != spec.slot
                                        || data.len() != slot.cbuf_lens[i] as usize
                                    {
                                        meta_match = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if meta_match {
                            prep_scratch.dyn_offsets[..n_cbufs]
                                .copy_from_slice(&slot.dyn_offsets[..n_cbufs]);
                            note_ubo_reuses(ring, slot.min_dyn_pos_abs, slot.min_static_pos_abs);
                            pdesc.bump_pers_hit();
                            if let (Some(p), Some(t)) = (perf, t_cb) {
                                Vk3dPerfAtomics::add_ns(&p.wk_cb_ns, t);
                            }
                            return Ok(Some(PreparedSet0 {
                                set: fast_hit_set,
                                dyn_offset_count: n_cbufs as u8,
                                allocated_from_reusable: false,
                                allocated_from_persistent: false,
                                persistent_pool_refused: false,
                            }));
                        }
                    }
                }
            }
            let safe_ends = *safe_end_abs;
            let mut ring_buf_cur = ring_buf;
            let mut cur_ring_head = ring_head;
            let mut cur_static_head = static_head;
            let mut min_dyn_reuse = u64::MAX;
            let mut min_static_reuse = u64::MAX;
            let mut order_ok = true;
            let mut all_ids_nonzero = n_cbufs > 0 && n_cbufs <= 16 && cbuf_ids.len() >= n_cbufs;
            let mut seen_lens = [0_u32; 16];
            match cbufs {
                CbufSlices::Owned(owned) => {
                    for (binding_idx, (spec, (s, sl, data))) in
                        pipe.cbuf_bindings.iter().zip(owned.iter()).enumerate()
                    {
                        if *s != spec.stage || *sl != spec.slot {
                            order_ok = false;
                            break;
                        }
                        let data_len = data.len();
                        if binding_idx < 16 {
                            seen_lens[binding_idx] = u32::try_from(data_len).unwrap_or(u32::MAX);
                        }
                        let (upload_u64, upload_usize) = validate_cbuf_upload_range(
                            data_len,
                            spec.bound_bytes(data_len),
                            max_uniform_buffer_range,
                        )?;
                        let cbuf_id = cbuf_ids.get(binding_idx).copied().unwrap_or(0);
                        if cbuf_id == 0 {
                            all_ids_nonzero = false;
                        }
                        let offset = if let Some((r_id, pos_abs, phys_off, pre_len)) =
                            data.as_pre_staged()
                        {
                            if ring_buf_cur != ring_buf
                                || upload_u64 > u64::from(pre_len)
                                || !ring.note_reuse_prestaged(r_id, pos_abs, u64::from(pre_len))
                            {
                                return Err(E::RecorderStateViolation("stale_prestaged_ubo_ring"));
                            }
                            u64::from(phys_off)
                        } else if l0_partial_ok
                            && ring_buf_cur == ring_buf
                            && cbuf_id != 0
                            && binding_idx < 16
                            && {
                                let l0_slot = &prep_scratch.fast_set0_l0[l0_idx];
                                l0_slot.cbuf_ids[binding_idx] == cbuf_id
                                    && l0_slot.cbuf_lens[binding_idx] as usize == data_len
                            }
                        {
                            let l0_slot = &prep_scratch.fast_set0_l0[l0_idx];
                            min_dyn_reuse = min_dyn_reuse.min(l0_slot.min_dyn_pos_abs);
                            min_static_reuse = min_static_reuse.min(l0_slot.min_static_pos_abs);
                            u64::from(l0_slot.dyn_offsets[binding_idx])
                        } else if cbuf_id != 0
                            && let Ok(ulen) = u32::try_from(upload_u64)
                        {
                            match cache.get_or_set_idx_for_binding(
                                binding_idx,
                                cbuf_id,
                                ulen,
                                cur_ring_head,
                                cur_static_head,
                            ) {
                                Ok((off, pos_abs)) => {
                                    fold_ubo_reuse(pos_abs, &mut min_dyn_reuse, &mut min_static_reuse);
                                    off
                                }
                                Err((set_idx, promote_static)) => {
                                    let (_, off) = stage_or_alloc_cbuf_miss(
                                        ctx,
                                        arena,
                                        ring,
                                        cache,
                                        &mut ring_buf_cur,
                                        &mut min_dyn_reuse,
                                        &mut min_static_reuse,
                                        &mut all_ubos_persistent,
                                        transient,
                                        data.as_slice(),
                                        upload_usize,
                                        cbuf_id,
                                        binding_idx,
                                        Some((set_idx, ulen, promote_static)),
                                        cbuf_align,
                                        safe_ends,
                                        host_flags,
                                    )?;
                                    cur_ring_head = ring.head_abs();
                                    cur_static_head = ring.static_head_abs();
                                    if l0_partial_ok {
                                        l0_partial_ok = prep_scratch.fast_set0_l0[l0_idx]
                                            .is_within_reuse_windows(
                                                cur_ring_head,
                                                cur_static_head,
                                            );
                                    }
                                    off
                                }
                            }
                        } else {
                            let miss_set = (cbuf_id != 0)
                                .then(|| u32::try_from(upload_u64).ok())
                                .flatten()
                                .map(|ulen| (UniformKeepCache::set_idx(cbuf_id, ulen), ulen, false));
                            let (_, off) = stage_or_alloc_cbuf_miss(
                                ctx,
                                arena,
                                ring,
                                cache,
                                &mut ring_buf_cur,
                                &mut min_dyn_reuse,
                                &mut min_static_reuse,
                                &mut all_ubos_persistent,
                                transient,
                                data.as_slice(),
                                upload_usize,
                                cbuf_id,
                                binding_idx,
                                miss_set,
                                cbuf_align,
                                safe_ends,
                                host_flags,
                            )?;
                            cur_ring_head = ring.head_abs();
                            cur_static_head = ring.static_head_abs();
                            if l0_partial_ok {
                                l0_partial_ok = prep_scratch.fast_set0_l0[l0_idx]
                                    .is_within_reuse_windows(cur_ring_head, cur_static_head);
                            }
                            off
                        };
                        push_dynamic_offset(
                            &mut prep_scratch.dyn_offsets,
                            &mut dyn_offset_count,
                            offset,
                        )?;
                    }
                }
                CbufSlices::Raw(raw) => {
                    for (binding_idx, (spec, &(s, sl, data))) in
                        pipe.cbuf_bindings.iter().zip(raw.iter()).enumerate()
                    {
                        if s != spec.stage || sl != spec.slot {
                            order_ok = false;
                            break;
                        }
                        let data_len = data.len();
                        if binding_idx < 16 {
                            seen_lens[binding_idx] = u32::try_from(data_len).unwrap_or(u32::MAX);
                        }
                        let (upload_u64, upload_usize) = validate_cbuf_upload_range(
                            data_len,
                            spec.bound_bytes(data_len),
                            max_uniform_buffer_range,
                        )?;
                        let cbuf_id = cbuf_ids.get(binding_idx).copied().unwrap_or(0);
                        if cbuf_id == 0 {
                            all_ids_nonzero = false;
                        }
                        let offset = if l0_partial_ok
                            && ring_buf_cur == ring_buf
                            && cbuf_id != 0
                            && binding_idx < 16
                            && {
                                let l0_slot = &prep_scratch.fast_set0_l0[l0_idx];
                                l0_slot.cbuf_ids[binding_idx] == cbuf_id
                                    && l0_slot.cbuf_lens[binding_idx] as usize == data_len
                            }
                        {
                            let l0_slot = &prep_scratch.fast_set0_l0[l0_idx];
                            min_dyn_reuse = min_dyn_reuse.min(l0_slot.min_dyn_pos_abs);
                            min_static_reuse = min_static_reuse.min(l0_slot.min_static_pos_abs);
                            u64::from(l0_slot.dyn_offsets[binding_idx])
                        } else if cbuf_id != 0
                            && let Ok(ulen) = u32::try_from(upload_u64)
                        {
                            match cache.get_or_set_idx_for_binding(
                                binding_idx,
                                cbuf_id,
                                ulen,
                                cur_ring_head,
                                cur_static_head,
                            ) {
                                Ok((off, pos_abs)) => {
                                    fold_ubo_reuse(pos_abs, &mut min_dyn_reuse, &mut min_static_reuse);
                                    off
                                }
                                Err((set_idx, promote_static)) => {
                                    let (_, off) = stage_or_alloc_cbuf_miss(
                                        ctx,
                                        arena,
                                        ring,
                                        cache,
                                        &mut ring_buf_cur,
                                        &mut min_dyn_reuse,
                                        &mut min_static_reuse,
                                        &mut all_ubos_persistent,
                                        transient,
                                        data,
                                        upload_usize,
                                        cbuf_id,
                                        binding_idx,
                                        Some((set_idx, ulen, promote_static)),
                                        cbuf_align,
                                        safe_ends,
                                        host_flags,
                                    )?;
                                    cur_ring_head = ring.head_abs();
                                    cur_static_head = ring.static_head_abs();
                                    if l0_partial_ok {
                                        l0_partial_ok = prep_scratch.fast_set0_l0[l0_idx]
                                            .is_within_reuse_windows(
                                                cur_ring_head,
                                                cur_static_head,
                                            );
                                    }
                                    off
                                }
                            }
                        } else {
                            let miss_set = (cbuf_id != 0)
                                .then(|| u32::try_from(upload_u64).ok())
                                .flatten()
                                .map(|ulen| (UniformKeepCache::set_idx(cbuf_id, ulen), ulen, false));
                            let (_, off) = stage_or_alloc_cbuf_miss(
                                ctx,
                                arena,
                                ring,
                                cache,
                                &mut ring_buf_cur,
                                &mut min_dyn_reuse,
                                &mut min_static_reuse,
                                &mut all_ubos_persistent,
                                transient,
                                data,
                                upload_usize,
                                cbuf_id,
                                binding_idx,
                                miss_set,
                                cbuf_align,
                                safe_ends,
                                host_flags,
                            )?;
                            cur_ring_head = ring.head_abs();
                            cur_static_head = ring.static_head_abs();
                            if l0_partial_ok {
                                l0_partial_ok = prep_scratch.fast_set0_l0[l0_idx]
                                    .is_within_reuse_windows(cur_ring_head, cur_static_head);
                            }
                            off
                        };
                        push_dynamic_offset(
                            &mut prep_scratch.dyn_offsets,
                            &mut dyn_offset_count,
                            offset,
                        )?;
                    }
                }
            }
            note_ubo_reuses(ring, min_dyn_reuse, min_static_reuse);
            if order_ok && all_ubos_persistent && ring_buf_cur == ring_buf {
                if n_cbufs > 0
                    && n_cbufs <= 16
                    && cbuf_ids.len() >= n_cbufs
                    && (min_dyn_reuse != u64::MAX || min_static_reuse != u64::MAX)
                    && usize::from(dyn_offset_count) == n_cbufs
                {
                    let last = &mut prep_scratch.fast_set0_l0[l0_idx];
                    last.set_raw = set_raw;
                    last.layout_raw = layout_raw;
                    last.ring_buf_raw = ring_raw;
                    last.min_dyn_pos_abs = min_dyn_reuse;
                    last.min_static_pos_abs = min_static_reuse;
                    last.clear_gen = cache.clear_gen();
                    last.cbuf_count = dyn_offset_count;
                    last.all_ids_nonzero = all_ids_nonzero;
                    last.cbuf_ids[..n_cbufs].copy_from_slice(&cbuf_ids[..n_cbufs]);
                    last.cbuf_lens[..n_cbufs].copy_from_slice(&seen_lens[..n_cbufs]);
                    last.dyn_offsets[..n_cbufs]
                        .copy_from_slice(&prep_scratch.dyn_offsets[..n_cbufs]);
                }
                pdesc.bump_pers_hit();
                if let (Some(p), Some(t)) = (perf, t_cb) {
                    Vk3dPerfAtomics::add_ns(&p.wk_cb_ns, t);
                }
                return Ok(Some(PreparedSet0 {
                    set: fast_hit_set,
                    dyn_offset_count,
                    allocated_from_reusable: false,
                    allocated_from_persistent: false,
                    persistent_pool_refused: false,
                }));
            }
            dyn_offset_count = 0;
            all_ubos_persistent = use_dynamic_ubos || pipe.cbuf_bindings.is_empty();
        }
    }

    prep_scratch.bufs.clear();
    let mut fast_cbufs_done = false;
    if cbufs.len() == pipe.cbuf_bindings.len()
        && !has_resident_ubos
        && !has_indirect_ubo_patches
        && let (Some((ring, safe_end_abs)), Some(cache)) =
            (ubo_ring.as_mut(), uniform_keep_cache.as_deref_mut())
    {
        // Compact hoisted fast path: verifies binding order inline (eliminating a separate
        // pre-pass over `pipe.cbuf_bindings`), keeps the `UniformKeepCache` hit loop tiny, and
        // pushes staging/transient misses out-of-line into `stage_or_alloc_cbuf_miss`.
        let safe_ends = *safe_end_abs;
        let mut ring_buf = ring.vk_buffer();
        let mut min_dyn_reuse = u64::MAX;
        let mut min_static_reuse = u64::MAX;
        let n_cbufs = pipe.cbuf_bindings.len();
        if prep_scratch.bufs.capacity() < n_cbufs {
            prep_scratch.bufs.reserve(n_cbufs);
        }
        let mut order_ok = true;
        match cbufs {
            CbufSlices::Owned(owned) => {
                for (binding_idx, (spec, (s, sl, data))) in
                    pipe.cbuf_bindings.iter().zip(owned.iter()).enumerate()
                {
                    if *s != spec.stage || *sl != spec.slot {
                        order_ok = false;
                        break;
                    }
                    let data_len = data.len();
                    let (upload_u64, upload_usize) = validate_cbuf_upload_range(
                        data_len,
                        spec.bound_bytes(data_len),
                        max_uniform_buffer_range,
                    )?;
                    let cbuf_id = cbuf_ids.get(binding_idx).copied().unwrap_or(0);
                    let (buf, offset) = if let Some((r_id, pos_abs, phys_off, pre_len)) =
                        data.as_pre_staged()
                    {
                        if ring_buf == vk::Buffer::null()
                            || upload_u64 > u64::from(pre_len)
                            || !ring.note_reuse_prestaged(r_id, pos_abs, u64::from(pre_len))
                        {
                            return Err(E::RecorderStateViolation("stale_prestaged_ubo_ring"));
                        }
                        (ring_buf, u64::from(phys_off))
                    } else if cbuf_id != 0
                        && ring_buf != vk::Buffer::null()
                        && let Ok(ulen) = u32::try_from(upload_u64)
                    {
                        match cache.get_or_set_idx_for_binding(
                            binding_idx,
                            cbuf_id,
                            ulen,
                            ring.head_abs(),
                            ring.static_head_abs(),
                        ) {
                            Ok((off, pos_abs)) => {
                                fold_ubo_reuse(pos_abs, &mut min_dyn_reuse, &mut min_static_reuse);
                                (ring_buf, off)
                            }
                            Err((set_idx, promote_static)) => stage_or_alloc_cbuf_miss(
                                ctx,
                                arena,
                                ring,
                                cache,
                                &mut ring_buf,
                                &mut min_dyn_reuse,
                                &mut min_static_reuse,
                                &mut all_ubos_persistent,
                                transient,
                                data.as_slice(),
                                upload_usize,
                                cbuf_id,
                                binding_idx,
                                Some((set_idx, ulen, promote_static)),
                                cbuf_align,
                                safe_ends,
                                host_flags,
                            )?,
                        }
                    } else {
                        let miss_set = (cbuf_id != 0)
                            .then(|| u32::try_from(upload_u64).ok())
                            .flatten()
                            .map(|ulen| (UniformKeepCache::set_idx(cbuf_id, ulen), ulen, false));
                        stage_or_alloc_cbuf_miss(
                            ctx,
                            arena,
                            ring,
                            cache,
                            &mut ring_buf,
                            &mut min_dyn_reuse,
                            &mut min_static_reuse,
                            &mut all_ubos_persistent,
                            transient,
                            data.as_slice(),
                            upload_usize,
                            cbuf_id,
                            binding_idx,
                            miss_set,
                            cbuf_align,
                            safe_ends,
                            host_flags,
                        )?
                    };
                    let desc_offset = if use_dynamic_ubos {
                        push_dynamic_offset(
                            &mut prep_scratch.dyn_offsets,
                            &mut dyn_offset_count,
                            offset,
                        )?;
                        0
                    } else {
                        offset
                    };
                    prep_scratch.bufs.push((
                        spec.descriptor_binding,
                        vk::DescriptorBufferInfo::default()
                            .buffer(buf)
                            .offset(desc_offset)
                            .range(upload_u64),
                    ));
                }
            }
            CbufSlices::Raw(raw) => {
                for (binding_idx, (spec, &(s, sl, data))) in
                    pipe.cbuf_bindings.iter().zip(raw.iter()).enumerate()
                {
                    if s != spec.stage || sl != spec.slot {
                        order_ok = false;
                        break;
                    }
                    let (upload_u64, upload_usize) = validate_cbuf_upload_range(
                        data.len(),
                        spec.bound_bytes(data.len()),
                        max_uniform_buffer_range,
                    )?;
                    let cbuf_id = cbuf_ids.get(binding_idx).copied().unwrap_or(0);
                    let (buf, offset) = if cbuf_id != 0
                        && ring_buf != vk::Buffer::null()
                        && let Ok(ulen) = u32::try_from(upload_u64)
                    {
                        match cache.get_or_set_idx_for_binding(
                            binding_idx,
                            cbuf_id,
                            ulen,
                            ring.head_abs(),
                            ring.static_head_abs(),
                        ) {
                            Ok((off, pos_abs)) => {
                                fold_ubo_reuse(pos_abs, &mut min_dyn_reuse, &mut min_static_reuse);
                                (ring_buf, off)
                            }
                            Err((set_idx, promote_static)) => stage_or_alloc_cbuf_miss(
                                ctx,
                                arena,
                                ring,
                                cache,
                                &mut ring_buf,
                                &mut min_dyn_reuse,
                                &mut min_static_reuse,
                                &mut all_ubos_persistent,
                                transient,
                                data,
                                upload_usize,
                                cbuf_id,
                                binding_idx,
                                Some((set_idx, ulen, promote_static)),
                                cbuf_align,
                                safe_ends,
                                host_flags,
                            )?,
                        }
                    } else {
                        let miss_set = (cbuf_id != 0)
                            .then(|| u32::try_from(upload_u64).ok())
                            .flatten()
                            .map(|ulen| (UniformKeepCache::set_idx(cbuf_id, ulen), ulen, false));
                        stage_or_alloc_cbuf_miss(
                            ctx,
                            arena,
                            ring,
                            cache,
                            &mut ring_buf,
                            &mut min_dyn_reuse,
                            &mut min_static_reuse,
                            &mut all_ubos_persistent,
                            transient,
                            data,
                            upload_usize,
                            cbuf_id,
                            binding_idx,
                            miss_set,
                            cbuf_align,
                            safe_ends,
                            host_flags,
                        )?
                    };
                    let desc_offset = if use_dynamic_ubos {
                        push_dynamic_offset(
                            &mut prep_scratch.dyn_offsets,
                            &mut dyn_offset_count,
                            offset,
                        )?;
                        0
                    } else {
                        offset
                    };
                    prep_scratch.bufs.push((
                        spec.descriptor_binding,
                        vk::DescriptorBufferInfo::default()
                            .buffer(buf)
                            .offset(desc_offset)
                            .range(upload_u64),
                    ));
                }
            }
        }
        note_ubo_reuses(ring, min_dyn_reuse, min_static_reuse);
        if order_ok {
            fast_cbufs_done = true;
        } else {
            prep_scratch.bufs.clear();
            dyn_offset_count = 0;
            all_ubos_persistent = use_dynamic_ubos || pipe.cbuf_bindings.is_empty();
        }
    }
    if !fast_cbufs_done {
        let in_binding_order = cbufs.len() == pipe.cbuf_bindings.len()
            && pipe
                .cbuf_bindings
                .iter()
                .enumerate()
                .all(|(i, spec)| cbufs.stage_slot(i) == Some((spec.stage, spec.slot)));
        let provided_cbufs = if in_binding_order {
            None
        } else {
            Some(validate_cbufs_compact(cbufs)?)
        };
        let mut alloc_or_keep_cbuf = |binding_idx: usize,
                                      data: &[u8],
                                      cbuf_id: u64,
                                      upload_u64: u64,
                                      upload_usize: usize,
                                      ubo_ring: &mut Option<(&mut UboRingBuffer, (u64, u64))>,
                                      arena: &mut UploadArena,
                                      transient: &mut DrawTransient,
                                      all_ubos_persistent: &mut bool|
         -> Res<(vk::Buffer, u64)> {
            if let Some((ring, safe_end_abs)) = ubo_ring.as_mut() {
                let upload_u32 = u32::try_from(upload_u64).ok();
                let miss_set = if cbuf_id != 0
                    && let Some(ulen) = upload_u32
                    && let Some(cache) = uniform_keep_cache.as_deref_mut()
                {
                    match cache.get_or_set_idx_for_binding(
                        binding_idx,
                        cbuf_id,
                        ulen,
                        ring.head_abs(),
                        ring.static_head_abs(),
                    ) {
                        Ok((off, pos_abs)) => {
                            let buf = ring.vk_buffer();
                            if buf != vk::Buffer::null() {
                                ring.note_reuse(pos_abs);
                                return Ok((buf, off));
                            }
                            None
                        }
                        Err((set_idx, promote_static)) => Some((set_idx, ulen, promote_static)),
                    }
                } else {
                    None
                };
                let upload_slice = data
                    .get(..upload_usize)
                    .ok_or(E::RecorderStateViolation("cbuf_buffer_too_small"))?;
                let staged = if miss_set.is_some_and(|(_, _, promote)| promote) {
                    ring.stage_static_ubo(ctx, upload_slice, cbuf_align, safe_end_abs.1)
                        .or_else(|| ring.stage_ubo(ctx, upload_slice, cbuf_align, safe_end_abs.0))
                } else {
                    ring.stage_ubo(ctx, upload_slice, cbuf_align, safe_end_abs.0)
                };
                if let Some((buf, off, pos_abs)) = staged {
                    if let Some((set_idx, ulen, _)) = miss_set
                        && let Some(cache) = uniform_keep_cache.as_deref_mut()
                    {
                        cache.insert_at_set_after_miss_for_binding(binding_idx, set_idx, cbuf_id, ulen, pos_abs);
                    }
                    return Ok((buf, off));
                }
            }
            *all_ubos_persistent = false;
            let upload_slice = data
                .get(..upload_usize)
                .ok_or(E::RecorderStateViolation("cbuf_buffer_too_small"))?;
            alloc_transient_buffer(
                ctx,
                arena,
                upload_slice,
                cbuf_align,
                BufUse::UNIFORM_BUFFER
                    .bitor(BufUse::STORAGE_BUFFER)
                    .bitor(BufUse::TRANSFER_DST),
                host_flags,
                transient,
            )
        };
        let mut resolve_cbuf_desc = |binding_idx: usize,
                                     spec: &CbufBindingSpec,
                                     ubo_ring: &mut Option<(&mut UboRingBuffer, (u64, u64))>,
                                     arena: &mut UploadArena,
                                     transient: &mut DrawTransient,
                                     resident_ssbos: &mut ResidentSsboBuffers,
                                     ubo_gpu_copies: &mut Option<
            &mut Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>,
        >,
                                     all_ubos_persistent: &mut bool|
         -> Res<(vk::Buffer, u64, u64)> {
            if has_resident_ubos
                && let Some((cid, buf_offset, len)) =
                    resident_ssbos.resident_ubo_binding(spec.stage, spec.slot)
            {
                let (upload_u64, _) = validate_cbuf_upload_range(
                    len,
                    spec.bound_bytes(len),
                    max_uniform_buffer_range,
                )?;
                let req_end = buf_offset
                    .checked_add(upload_u64)
                    .ok_or(E::RecorderStateViolation("ubo_range_overflow"))?;
                let src_buf = resident_ssbos
                    .buffer_range_by_content_id(ctx, cid, buf_offset, req_end, host_flags)?
                    .ok_or(E::RecorderStateViolation("missing_resident_3d_ubo"))?;
                let direct_ok = buf_offset.is_multiple_of(cbuf_align)
                    && (!use_dynamic_ubos || u32::try_from(buf_offset).is_ok());
                if direct_ok {
                    return Ok((src_buf, buf_offset, upload_u64));
                }
                if let Some(copies) = ubo_gpu_copies.as_deref_mut() {
                    *all_ubos_persistent = false;
                    let copy_alloc_len = upload_u64.max(16);
                    let reserved = ubo_ring
                        .as_mut()
                        .and_then(|(ring, safe_end_abs)| {
                            ring.reserve_ubo_space(ctx, copy_alloc_len, cbuf_align, safe_end_abs.0)
                        })
                        .or_else(|| arena.reserve(ctx, copy_alloc_len, cbuf_align));
                    let (dst_buf, dst_off) = if let Some((buf, off)) = reserved {
                        (buf, off)
                    } else {
                        let dst = VkBufferEntry::create(
                            ctx,
                            copy_alloc_len,
                            BufUse::UNIFORM_BUFFER
                                .bitor(BufUse::STORAGE_BUFFER)
                                .bitor(BufUse::TRANSFER_DST),
                            Mpf::DEVICE_LOCAL,
                            true,
                        )?;
                        let dst_buf = dst.buffer;
                        transient.owned_buffers.push(dst);
                        (dst_buf, 0)
                    };
                    copies.push((src_buf, buf_offset, dst_buf, dst_off, upload_u64));
                    return Ok((dst_buf, dst_off, upload_u64));
                }
            }
            let src_idx = if let Some(ref table) = provided_cbufs {
                lookup_cbuf_index_compact(table, cbufs, spec.stage, spec.slot)
                    .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?
            } else {
                binding_idx
            };
            let data_len = cbufs
                .len_at(src_idx)
                .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
            let (upload_u64, upload_usize) = validate_cbuf_upload_range(
                data_len,
                spec.bound_bytes(data_len),
                max_uniform_buffer_range,
            )?;
            let patch_off = indirect_ubo_patch.and_then(|(src_buf, src_off, patches)| {
                patches
                    .iter()
                    .find(|&&(st, sl, off)| {
                        st == spec.stage && sl == spec.slot && off.saturating_add(8) <= upload_u64
                    })
                    .map(|&(_, _, off)| (src_buf, src_off, off))
            });
            if let Some((r_id, pos_abs, phys_off, pre_len)) = cbufs.pre_staged_at(src_idx) {
                let (ring, safe_end_abs) = ubo_ring
                    .as_mut()
                    .ok_or(E::RecorderStateViolation("missing_prestaged_ubo_ring"))?;
                let ring_buf = ring.vk_buffer();
                if ring_buf == vk::Buffer::null()
                    || upload_u64 > u64::from(pre_len)
                    || !ring.note_reuse_prestaged(r_id, pos_abs, u64::from(pre_len))
                {
                    return Err(E::RecorderStateViolation("stale_prestaged_ubo_ring"));
                }
                if let Some((src_buf, src_off, patch_byte_off)) = patch_off
                    && let Some(copies) = ubo_gpu_copies.as_deref_mut()
                {
                    *all_ubos_persistent = false;
                    let copy_alloc_len = upload_u64.max(16);
                    let reserved = ring
                        .reserve_ubo_space(ctx, copy_alloc_len, cbuf_align, safe_end_abs.0)
                        .or_else(|| arena.reserve(ctx, copy_alloc_len, cbuf_align));
                    let (dst_buf, dst_off) = if let Some((b, o)) = reserved {
                        (b, o)
                    } else {
                        let dst = VkBufferEntry::create(
                            ctx,
                            copy_alloc_len,
                            BufUse::UNIFORM_BUFFER
                                .bitor(BufUse::STORAGE_BUFFER)
                                .bitor(BufUse::TRANSFER_DST),
                            Mpf::DEVICE_LOCAL,
                            true,
                        )?;
                        let dst_buf = dst.buffer;
                        transient.owned_buffers.push(dst);
                        (dst_buf, 0)
                    };
                    copies.push((ring_buf, u64::from(phys_off), dst_buf, dst_off, upload_u64));
                    copies.push((
                        src_buf,
                        src_off,
                        dst_buf,
                        dst_off.saturating_add(patch_byte_off),
                        8,
                    ));
                    return Ok((dst_buf, dst_off, upload_u64));
                }
                return Ok((ring_buf, u64::from(phys_off), upload_u64));
            }
            let data = cbufs
                .slice_at(src_idx)
                .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
            let cbuf_id = cbuf_ids.get(src_idx).copied().unwrap_or(0);
            let eff_cbuf_id = if patch_off.is_some() { 0 } else { cbuf_id };
            let (buf, offset) = alloc_or_keep_cbuf(
                binding_idx,
                data,
                eff_cbuf_id,
                upload_u64,
                upload_usize,
                ubo_ring,
                arena,
                transient,
                all_ubos_persistent,
            )?;
            if let Some((src_buf, src_off, patch_byte_off)) = patch_off
                && let Some(copies) = ubo_gpu_copies.as_deref_mut()
            {
                *all_ubos_persistent = false;
                copies.push((
                    src_buf,
                    src_off,
                    buf,
                    offset.saturating_add(patch_byte_off),
                    8,
                ));
            }
            Ok((buf, offset, upload_u64))
        };
        if in_binding_order && !has_resident_ubos && !has_indirect_ubo_patches {
            for (binding_idx, spec) in pipe.cbuf_bindings.iter().enumerate() {
                let data_len = cbufs
                    .len_at(binding_idx)
                    .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
                let (upload_u64, upload_usize) = validate_cbuf_upload_range(
                    data_len,
                    spec.bound_bytes(data_len),
                    max_uniform_buffer_range,
                )?;
                let (buf, offset) = if let Some((r_id, pos_abs, phys_off, pre_len)) =
                    cbufs.pre_staged_at(binding_idx)
                {
                    let (ring, _) = ubo_ring
                        .as_mut()
                        .ok_or(E::RecorderStateViolation("missing_prestaged_ubo_ring"))?;
                    let ring_buf = ring.vk_buffer();
                    if ring_buf == vk::Buffer::null()
                        || upload_u64 > u64::from(pre_len)
                        || !ring.note_reuse_prestaged(r_id, pos_abs, u64::from(pre_len))
                    {
                        return Err(E::RecorderStateViolation("stale_prestaged_ubo_ring"));
                    }
                    (ring_buf, u64::from(phys_off))
                } else {
                    let data = cbufs
                        .slice_at(binding_idx)
                        .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
                    let cbuf_id = cbuf_ids.get(binding_idx).copied().unwrap_or(0);
                    alloc_or_keep_cbuf(
                        binding_idx,
                        data,
                        cbuf_id,
                        upload_u64,
                        upload_usize,
                        &mut ubo_ring,
                        arena,
                        transient,
                        &mut all_ubos_persistent,
                    )?
                };
                let desc_offset = if use_dynamic_ubos {
                    push_dynamic_offset(
                        &mut prep_scratch.dyn_offsets,
                        &mut dyn_offset_count,
                        offset,
                    )?;
                    0
                } else {
                    offset
                };
                prep_scratch.bufs.push((
                    spec.descriptor_binding,
                    vk::DescriptorBufferInfo::default()
                        .buffer(buf)
                        .offset(desc_offset)
                        .range(upload_u64),
                ));
            }
        } else {
            for (binding_idx, spec) in pipe.cbuf_bindings.iter().enumerate() {
                let (buf, offset, upload_u64) = resolve_cbuf_desc(
                    binding_idx,
                    spec,
                    &mut ubo_ring,
                    arena,
                    transient,
                    resident_ssbos,
                    &mut ubo_gpu_copies,
                    &mut all_ubos_persistent,
                )?;
                let desc_offset = if use_dynamic_ubos {
                    push_dynamic_offset(
                        &mut prep_scratch.dyn_offsets,
                        &mut dyn_offset_count,
                        offset,
                    )?;
                    0
                } else {
                    offset
                };
                prep_scratch.bufs.push((
                    spec.descriptor_binding,
                    vk::DescriptorBufferInfo::default()
                        .buffer(buf)
                        .offset(desc_offset)
                        .range(upload_u64),
                ));
            }
        }
    }
    let buffer_infos: &[(u32, vk::DescriptorBufferInfo)] = &prep_scratch.bufs;
    if let (Some(p), Some(t)) = (perf, t_cb) {
        Vk3dPerfAtomics::add_ns(&p.wk_cb_ns, t);
    }

    let (ssbo_infos, all_ssbos_persistent): (&[(u32, vk::DescriptorBufferInfo)], bool) =
        if pipe.ssbo_bindings.is_empty() && shared_ssbos.is_empty() {
            (&[], true)
        } else {
            let t_ssbo = timing_on.then(Instant::now);
            let all_p = prepare_ssbo_descriptors_into(
                ctx,
                &pipe.ssbo_bindings,
                ssbos,
                shared_ssbos,
                min_ssbo_offset_align,
                host_flags,
                arena,
                transient,
                resident_ssbos,
                &mut prep_scratch.ssbos,
            )?;
            if let (Some(p), Some(t)) = (perf, t_ssbo) {
                Vk3dPerfAtomics::add_ns(&p.wk_ssbo_ns, t);
            }
            (&prep_scratch.ssbos, all_p)
        };

    prep_scratch.imgs.clear();
    prep_scratch.texel_bufs.clear();
    for spec in &pipe.tex2d_bindings {
        let tex = bound_textures
            .get(&(spec.stage.as_u8(), spec.slot))
            .ok_or(E::RecorderStateViolation("missing_texture_2d_binding"))?;
        if spec.is_texel_buffer {
            if tex.buffer_view == vk::BufferView::null() {
                return Err(E::RecorderStateViolation("missing_texel_buffer_view"));
            }
            prep_scratch
                .texel_bufs
                .push((spec.descriptor_binding, tex.buffer_view));
        } else {
            let info = vk::DescriptorImageInfo::default()
                .sampler(tex.sampler)
                .image_view(tex.view)
                .image_layout(tex.layout);
            prep_scratch.imgs.push((spec.descriptor_binding, info));
        }
    }
    let image_infos: &[(u32, vk::DescriptorImageInfo)] = &prep_scratch.imgs;
    let texel_buf_infos: &[(u32, vk::BufferView)] = &prep_scratch.texel_bufs;
    let storage_img_infos = if pipe.storage_image_bindings.is_empty() && storage_images.is_empty() {
        Vec::new()
    } else {
        let t_simg = timing_on.then(Instant::now);
        let infos = prepare_graphics_storage_images(
            ctx,
            dev,
            &pipe.storage_image_bindings,
            storage_images,
            resident_storage_views,
            host_flags,
            transient,
        )?;
        if let (Some(p), Some(t)) = (perf, t_simg) {
            Vk3dPerfAtomics::add_ns(&p.wk_simg_ns, t);
        }
        infos
    };
    let t_dset = timing_on.then(Instant::now);
    let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
    let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
    let cacheable_shape = texel_buf_infos.is_empty()
        && total_bufs <= DESC_CACHE_MAX_BUFS
        && total_imgs <= DESC_CACHE_MAX_IMGS;
    let use_persistent = allow_persistent_desc
        && cacheable_shape
        && all_ubos_persistent
        && all_ssbos_persistent
        && storage_img_infos.is_empty()
        && ubo_gpu_copies.as_deref().is_none_or(Vec::is_empty)
        && persistent_pool != vk::DescriptorPool::null()
        && persistent_desc_cache.is_some();
    let mut persistent_pool_refused = false;
    if use_persistent && let Some(cache) = persistent_desc_cache.as_deref_mut() {
        let cache_hash = match cache.get_hit_or_compute_hash(
            pipe.descriptor_set_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            &storage_img_infos,
        ) {
            Ok(cached_set) => {
                cache.bump_pers_hit();
                if pipe.fixed_dynamic_set0_fast
                    && !has_resident_ubos
                    && !has_indirect_ubo_patches
                    && let Some((ring, _)) = ubo_ring.as_ref()
                {
                    let ring_buf = ring.vk_buffer();
                    let ring_raw = vk::Handle::as_raw(ring_buf);
                    if ring_raw != 0
                        && buffer_infos.iter().all(|(_, info)| info.buffer == ring_buf)
                    {
                        if pipe.fixed_dynamic_ubo_only {
                            pipe.fixed_ring_buf_raw.store(ring_raw, Ordering::Relaxed);
                            pipe.fixed_ring_gen.store(cache.clear_gen(), Ordering::Relaxed);
                            pipe.fixed_ring_set_raw
                                .store(vk::Handle::as_raw(cached_set), Ordering::Relaxed);
                        } else {
                            let put_ssbo_gen = if ssbos.is_empty() && shared_ssbos.is_empty() {
                                resident_ssbos.draw_ssbo_gen()
                            } else {
                                0
                            };
                            put_pipe_set0_cache(
                                &mut prep_scratch.pipe_set0_hot,
                                &mut prep_scratch.pipe_set0_cold,
                                pipe,
                                cache.clear_gen(),
                                ring_raw,
                                bound_textures.mut_gen(),
                                put_ssbo_gen,
                                buffer_infos,
                                ssbo_infos,
                                image_infos,
                                cached_set,
                            );
                        }
                    }
                }
                if let (Some(p), Some(t)) = (perf, t_dset) {
                    Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
                }
                return Ok(Some(PreparedSet0 {
                    set: cached_set,
                    dyn_offset_count,
                    allocated_from_reusable: false,
                    allocated_from_persistent: false,
                    persistent_pool_refused,
                }));
            }
            Err(hash) => {
                DESC_PERS_MISS.fetch_add(1, Ordering::Relaxed);
                cache.record_pers_miss_reason(
                    pipe.descriptor_set_layout,
                    buffer_infos,
                    ssbo_infos,
                    image_infos,
                    &storage_img_infos,
                );
                hash
            }
        };
        // A driver may run out of a pool long before the number of sets that rotates it.
        if let Some(set) = try_allocate_set(dev, persistent_pool, pipe.descriptor_set_layout) {
            write_set0_descriptor_set(
                dev,
                pipe,
                buffer_infos,
                ssbo_infos,
                image_infos,
                &texel_buf_infos,
                &storage_img_infos,
                set,
            );
            let ring_buf = ubo_ring
                .as_ref()
                .map_or(vk::Buffer::null(), |(r, _)| r.vk_buffer());
            cache.insert_from_infos_tracking(
                cache_hash,
                pipe.descriptor_set_layout,
                buffer_infos,
                ssbo_infos,
                image_infos,
                &storage_img_infos,
                ring_buf,
                set,
            );
            if pipe.fixed_dynamic_set0_fast
                && !has_resident_ubos
                && !has_indirect_ubo_patches
            {
                let ring_raw = vk::Handle::as_raw(ring_buf);
                if ring_raw != 0
                    && buffer_infos.iter().all(|(_, info)| info.buffer == ring_buf)
                {
                    if pipe.fixed_dynamic_ubo_only {
                        pipe.fixed_ring_buf_raw.store(ring_raw, Ordering::Relaxed);
                        pipe.fixed_ring_gen.store(cache.clear_gen(), Ordering::Relaxed);
                        pipe.fixed_ring_set_raw
                            .store(vk::Handle::as_raw(set), Ordering::Relaxed);
                    } else {
                        let put_ssbo_gen = if ssbos.is_empty() && shared_ssbos.is_empty() {
                            resident_ssbos.draw_ssbo_gen()
                        } else {
                            0
                        };
                        put_pipe_set0_cache(
                            &mut prep_scratch.pipe_set0_hot,
                            &mut prep_scratch.pipe_set0_cold,
                            pipe,
                            cache.clear_gen(),
                            ring_raw,
                            bound_textures.mut_gen(),
                            put_ssbo_gen,
                            buffer_infos,
                            ssbo_infos,
                            image_infos,
                            set,
                        );
                    }
                }
            }
            if let (Some(p), Some(t)) = (perf, t_dset) {
                Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
            }
            return Ok(Some(PreparedSet0 {
                set,
                dyn_offset_count,
                allocated_from_reusable: false,
                allocated_from_persistent: true,
                persistent_pool_refused: false,
            }));
        }
        persistent_pool_refused = true;
    }
    if !allow_persistent_desc {
        DESC_NP_ALLOW.fetch_add(1, Ordering::Relaxed);
    } else if !cacheable_shape {
        DESC_NP_SHAPE.fetch_add(1, Ordering::Relaxed);
        if !texel_buf_infos.is_empty() {
            DESC_NP_SHAPE_TEXEL.fetch_add(1, Ordering::Relaxed);
        }
        if total_bufs > DESC_CACHE_MAX_BUFS {
            DESC_NP_SHAPE_BUFS.fetch_add(1, Ordering::Relaxed);
        }
        if total_imgs > DESC_CACHE_MAX_IMGS {
            DESC_NP_SHAPE_IMGS.fetch_add(1, Ordering::Relaxed);
        }
    } else if !all_ubos_persistent {
        DESC_NP_UBO.fetch_add(1, Ordering::Relaxed);
        if !pipe.use_dynamic_ubos {
            DESC_NP_UBO_NONDYN.fetch_add(1, Ordering::Relaxed);
            DESC_NP_UBO_MAX_CBUFS.fetch_max(pipe.cbuf_bindings.len() as u64, Ordering::Relaxed);
        } else {
            DESC_NP_UBO_RING.fetch_add(1, Ordering::Relaxed);
        }
    } else if !all_ssbos_persistent {
        DESC_NP_SSBO.fetch_add(1, Ordering::Relaxed);
    } else if !storage_img_infos.is_empty() {
        DESC_NP_SIMG.fetch_add(1, Ordering::Relaxed);
    } else if !ubo_gpu_copies.as_deref().is_none_or(Vec::is_empty) {
        DESC_NP_UBOCOPY.fetch_add(1, Ordering::Relaxed);
    }
    let cacheable_set = reusable_pool != vk::DescriptorPool::null() && cacheable_shape;
    let cache_hash = if cacheable_set && let Some(cache) = desc_set_cache.as_deref_mut() {
        match cache.get_hit_or_compute_hash(
            pipe.descriptor_set_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            &storage_img_infos,
        ) {
            Ok(cached_set) => {
                DESC_REUS_HIT.fetch_add(1, Ordering::Relaxed);
                if let (Some(p), Some(t)) = (perf, t_dset) {
                    Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
                }
                return Ok(Some(PreparedSet0 {
                    set: cached_set,
                    dyn_offset_count,
                    allocated_from_reusable: false,
                    allocated_from_persistent: false,
                    persistent_pool_refused,
                }));
            }
            Err(hash) => {
                DESC_REUS_MISS.fetch_add(1, Ordering::Relaxed);
                Some(hash)
            }
        }
    } else {
        None
    };
    let res = allocate_and_write_set0_descriptor_set(
        dev,
        pipe,
        buffer_infos,
        ssbo_infos,
        image_infos,
        &texel_buf_infos,
        &storage_img_infos,
        reusable_pool,
        transient,
    );
    if let (Ok(set), Some(hash), Some(cache)) = (&res, cache_hash, desc_set_cache)
        && transient.desc_pool == vk::DescriptorPool::null()
    {
        let ring_buf = ubo_ring
            .as_ref()
            .map_or(vk::Buffer::null(), |(r, _)| r.vk_buffer());
        cache.insert_from_infos_tracking(
            hash,
            pipe.descriptor_set_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            &storage_img_infos,
            ring_buf,
            *set,
        );
    }
    let allocated_from_reusable =
        reusable_pool != vk::DescriptorPool::null() && transient.desc_pool == vk::DescriptorPool::null();
    let res = res.map(|set| {
        Some(PreparedSet0 {
            set,
            dyn_offset_count,
            allocated_from_reusable,
            allocated_from_persistent: false,
            persistent_pool_refused,
        })
    });
    if let (Some(p), Some(t)) = (perf, t_dset) {
        Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
    }
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set helper accepts reusable pool alongside per-draw fallback pool"
)]
#[expect(
    clippy::too_many_lines,
    reason = "writes one descriptor per binding kind of the set"
)]
fn allocate_and_write_set0_descriptor_set(
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
    ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
    image_infos: &[(u32, vk::DescriptorImageInfo)],
    texel_buf_infos: &[(u32, vk::BufferView)],
    storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    reusable_pool: vk::DescriptorPool,
    transient: &mut DrawTransient,
) -> Res<vk::DescriptorSet> {
    let set_layouts = [pipe.descriptor_set_layout];
    let reusable_set = try_allocate_set(dev, reusable_pool, pipe.descriptor_set_layout);

    let ubo_desc_type = cbuf_desc_type(pipe.use_dynamic_ubos, false);
    let desc_set = if let Some(set) = reusable_set {
        set
    } else {
        let mut pool_sizes = Vec::with_capacity(6);
        let texel_buf_count = pipe
            .tex2d_bindings
            .iter()
            .filter(|s| s.is_texel_buffer)
            .count();
        let sampled_img_count = pipe.tex2d_bindings.len().saturating_sub(texel_buf_count);
        let cbuf_ssbo_count = pipe
            .cbuf_bindings
            .iter()
            .filter(|s| s.as_storage_buffer)
            .count();
        let cbuf_ubo_count = pipe.cbuf_bindings.len().saturating_sub(cbuf_ssbo_count);
        let dyn_cbuf_ssbo_count = if pipe.use_dynamic_ubos {
            cbuf_ssbo_count
        } else {
            0
        };
        let static_ssbo_count = pipe.ssbo_bindings.len().saturating_add(if pipe.use_dynamic_ubos {
            0
        } else {
            cbuf_ssbo_count
        });
        for (count, ty, err_tag) in [
            (cbuf_ubo_count, ubo_desc_type, "cbuf_count_overflow"),
            (
                dyn_cbuf_ssbo_count,
                vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
                "cbuf_count_overflow",
            ),
            (
                static_ssbo_count,
                vk::DescriptorType::STORAGE_BUFFER,
                "ssbo_count_overflow",
            ),
            (
                sampled_img_count,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                "texture_2d_count_overflow",
            ),
            (
                texel_buf_count,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                "texture_2d_count_overflow",
            ),
            (
                pipe.storage_image_bindings.len(),
                vk::DescriptorType::STORAGE_IMAGE,
                "storage_image_count_overflow",
            ),
        ] {
            if count > 0 {
                let n = u32::try_from(count).map_err(|_| E::RecorderStateViolation(err_tag))?;
                pool_sizes.push(vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n));
            }
        }
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
        let pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        transient.desc_pool = pool;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        // SAFETY: `dev`, `pool`, and `pipe.descriptor_set_layout` are valid handles.
        let sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;
        sets.first().copied().ok_or_else(|| {
            vk_err(
                "vkAllocateDescriptorSets",
                vk::Result::ERROR_INITIALIZATION_FAILED,
            )
        })?
    };

    write_set0_descriptor_set(
        dev,
        pipe,
        buffer_infos,
        ssbo_infos,
        image_infos,
        texel_buf_infos,
        storage_img_infos,
        desc_set,
    );
    Ok(desc_set)
}

/// One set from `pool`, or `None` when the pool has no room for it.
pub(super) fn try_allocate_set(
    dev: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Option<vk::DescriptorSet> {
    if pool == vk::DescriptorPool::null() {
        return None;
    }
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&layout));
    let mut set = vk::DescriptorSet::null();
    // SAFETY: `dev`, `pool`, and `layout` are valid handles and
    // `alloc_info.descriptor_set_count == 1`, so writing one handle into `set` is sound.
    let alloc_res = unsafe {
        (dev.fp_v1_0().allocate_descriptor_sets)(
            dev.handle(),
            &raw const alloc_info,
            &raw mut set,
        )
    };
    (alloc_res == vk::Result::SUCCESS && set != vk::DescriptorSet::null()).then_some(set)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one list of descriptors per kind of binding"
)]
fn write_set0_descriptor_set(
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
    ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
    image_infos: &[(u32, vk::DescriptorImageInfo)],
    texel_buf_infos: &[(u32, vk::BufferView)],
    storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    desc_set: vk::DescriptorSet,
) {
    let total_writes = buffer_infos
        .len()
        .saturating_add(ssbo_infos.len())
        .saturating_add(image_infos.len())
        .saturating_add(texel_buf_infos.len())
        .saturating_add(storage_img_infos.len());
    macro_rules! fill_writes {
        ($push:expr) => {
            for (spec, (binding, buf_info)) in pipe.cbuf_bindings.iter().zip(buffer_infos.iter()) {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(cbuf_desc_type(
                            pipe.use_dynamic_ubos,
                            spec.as_storage_buffer,
                        ))
                        .buffer_info(std::slice::from_ref(buf_info)),
                );
            }
            for (binding, sb_info) in ssbo_infos {
                let (binding, element) = split_array_binding(*binding);
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(binding)
                        .dst_array_element(element)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(sb_info)),
                );
            }
            for (binding, img_info) in image_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(std::slice::from_ref(img_info)),
                );
            }
            for (binding, view) in texel_buf_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(view)),
                );
            }
            for (binding, si_info) in storage_img_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(std::slice::from_ref(si_info)),
                );
            }
        };
    }
    if total_writes <= 64 {
        let mut writes_arr = [vk::WriteDescriptorSet::default(); 64];
        let mut write_len = 0usize;
        fill_writes!(|w| {
            if let Some(slot) = writes_arr.get_mut(write_len) {
                *slot = w;
                write_len = write_len.saturating_add(1);
            }
        });
        let writes = writes_arr.get(..write_len).unwrap_or(&writes_arr);
        // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
        unsafe { dev.update_descriptor_sets(writes, &[]) };
    } else {
        let mut writes: Vec<vk::WriteDescriptorSet<'_>> = Vec::with_capacity(total_writes);
        fill_writes!(|w| writes.push(w));
        // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    }
}

/// Binds the bindless heap at set 1 when `pipe` reads it.
pub(super) fn bind_bindless_heap(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe: &Maxwell3dVkPipeline,
    heap: Option<&BindlessHeap>,
) {
    if let Some(heap) = heap
        && pipe.uses_bindless_heap()
    {
        // SAFETY: `cb` is recording; `heap.set` was allocated from a layout identically defined
        // to `pipe`'s set 1 layout, and the heap was synced before this draw was recorded.
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                pipe.pipeline_layout,
                viberden_shader::BINDLESS_HEAP_SET,
                &[heap.set],
                &[],
            );
        }
    }
}

pub(super) fn upload_transient_vertex_buffers(
    ctx: &VkHeadlessContext,
    layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    host_flags: Mpf,
    arena: &mut UploadArena,
    transient: &mut DrawTransient,
) -> Res<()> {
    if layout.attributes.is_empty() {
        return Ok(());
    }
    for stream in &layout.streams {
        let bytes = find_vertex_buffer_bytes(vertex_buffers, stream.binding)
            .filter(|b| !b.is_empty())
            .unwrap_or(&DUMMY_ZERO_VERTEX_INDEX_BYTES);
        let (buf, offset) = alloc_transient_buffer(
            ctx,
            arena,
            bytes,
            GEOMETRY_UPLOAD_ALIGN,
            BufUse::VERTEX_BUFFER,
            host_flags,
            transient,
        )?;
        let size_bytes = u64::try_from(bytes.len())
            .map_err(|_| E::RecorderStateViolation("invalid_maxwell_vertex_buffer_size"))?;
        transient
            .vbs
            .push((stream.binding, buf, offset, size_bytes));
    }
    Ok(())
}

pub(super) fn host_readback_buffer_barrier(
    buffer: vk::Buffer,
    size: u64,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .src_access_mask(Acc::TRANSFER_WRITE)
        .dst_access_mask(Acc::HOST_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .size(size)
}

/// Validates that every SPIR-V `GroupNonUniform*` subgroup capability declared in `spirv` is
/// supported by the physical device's `VkPhysicalDeviceSubgroupProperties` for `stage`.
pub(crate) fn validate_spirv_subgroup_caps(
    spirv: &[u32],
    stage: ShaderStage,
    min_subgroup_size: u32,
    subgroup_size: u32,
    supported_ops: vk::SubgroupFeatureFlags,
    supported_stages: vk::ShaderStageFlags,
) -> Res<()> {
    const OP_CAPABILITY: u32 = 17;
    const CAP_GROUP_NON_UNIFORM: u32 = 61;
    const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
    const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
    const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
    const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

    let mut required_ops = vk::SubgroupFeatureFlags::empty();
    let mut pos = 5usize;
    while let Some(&header) = spirv.get(pos) {
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        if wc == 0 {
            break;
        }
        if (header & 0xFFFF) == OP_CAPABILITY
            && wc >= 2
            && let Some(&cap) = spirv.get(pos.saturating_add(1))
        {
            match cap {
                CAP_GROUP_NON_UNIFORM => required_ops |= vk::SubgroupFeatureFlags::BASIC,
                CAP_GROUP_NON_UNIFORM_VOTE => required_ops |= vk::SubgroupFeatureFlags::VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC => {
                    required_ops |= vk::SubgroupFeatureFlags::ARITHMETIC;
                }
                CAP_GROUP_NON_UNIFORM_BALLOT => required_ops |= vk::SubgroupFeatureFlags::BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE => required_ops |= vk::SubgroupFeatureFlags::SHUFFLE,
                CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE => {
                    required_ops |= vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE;
                }
                CAP_GROUP_NON_UNIFORM_CLUSTERED => {
                    required_ops |= vk::SubgroupFeatureFlags::CLUSTERED;
                }
                CAP_GROUP_NON_UNIFORM_QUAD => required_ops |= vk::SubgroupFeatureFlags::QUAD,
                _ => {}
            }
        }
        pos = pos.saturating_add(wc);
    }
    if required_ops.is_empty() {
        return Ok(());
    }
    if min_subgroup_size < 32
        || !min_subgroup_size.is_power_of_two()
        || subgroup_size < min_subgroup_size
        || !subgroup_size.is_power_of_two()
    {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupSizeControlProperties::minSubgroupSize and subgroupSize must be powers of two >= 32",
        ));
    }
    let stage_flag = match stage {
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::TessControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ShaderStage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ShaderStage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        ShaderStage::Task => vk::ShaderStageFlags::TASK_EXT,
        ShaderStage::Mesh => vk::ShaderStageFlags::MESH_EXT,
    };
    if stage_flag.is_empty() || !supported_stages.contains(stage_flag) {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupProperties::supportedStages lacks active shader stage",
        ));
    }
    if !supported_ops.contains(required_ops) {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupProperties::supportedOperations lacks required subgroup ops",
        ));
    }
    Ok(())
}

pub(super) fn validate_graphics_subgroup_caps(
    spirv: &StageSpirvSet<'_>,
    topology: Maxwell3dTopology,
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    for (stage, words_opt) in [
        (topology.first_stage(), Some(spirv.vs)),
        (ShaderStage::TessControl, spirv.tcs),
        (ShaderStage::TessEval, spirv.tes),
        (topology.last_slot_stage(), spirv.gs),
        (ShaderStage::Fragment, spirv.fs),
    ] {
        if let Some(words) = words_opt {
            let (min_size, size) = if limits.mesh_subgroup_size_32
                && matches!(stage, ShaderStage::Task | ShaderStage::Mesh)
            {
                (32, 32)
            } else {
                (limits.min_subgroup_size, limits.subgroup_size)
            };
            validate_spirv_subgroup_caps(
                words,
                stage,
                min_size,
                size,
                limits.subgroup_supported_operations,
                limits.subgroup_supported_stages,
            )?;
        }
    }
    Ok(())
}

pub(super) fn validate_storage_image_feature_gates(
    bindings: &[StorageImageBindingSpec],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if bindings.is_empty() {
        return Ok(());
    }
    if bindings
        .iter()
        .any(|s| s.writable && s.stage == ShaderStage::Fragment)
        && !limits.fragment_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 fragmentStoresAndAtomics required for writable FS storage image",
        ));
    }
    if bindings.iter().any(|s| {
        s.writable
            && matches!(
                s.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
                    | ShaderStage::Task
                    | ShaderStage::Mesh
            )
    }) && !limits.vertex_pipeline_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 vertexPipelineStoresAndAtomics required for writable pre-fragment storage image",
        ));
    }
    if bindings
        .iter()
        .any(|s| s.readable && s.format == viberden_shader::ir::StorageImageFormat::Unknown)
        && !limits.storage_image_read_without_format
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageReadWithoutFormat required for formatless storage image read",
        ));
    }
    if bindings
        .iter()
        .any(|s| s.writable && s.format == viberden_shader::ir::StorageImageFormat::Unknown)
        && !limits.storage_image_write_without_format
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageWriteWithoutFormat required for formatless storage image write",
        ));
    }
    if bindings.iter().any(|s| s.format.needs_extended_formats())
        && !limits.storage_image_extended_formats
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageExtendedFormats required for extended storage image format",
        ));
    }
    Ok(())
}

pub(super) fn validate_ssbo_feature_gates(
    ssbo_bindings: &[SsboBindingSpec],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if ssbo_bindings.is_empty() {
        return Ok(());
    }
    if !limits.robust_buffer_access2 {
        return Err(E::MissingBaselineFeature(
            "VK_EXT_robustness2::robustBufferAccess2 required for SSBO bindings",
        ));
    }
    if ssbo_bindings
        .iter()
        .any(|s| s.writable && s.stage == ShaderStage::Fragment)
        && !limits.fragment_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 fragmentStoresAndAtomics required for writable FS SSBO",
        ));
    }
    if ssbo_bindings.iter().any(|s| {
        s.writable
            && matches!(
                s.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
                    | ShaderStage::Task
                    | ShaderStage::Mesh
            )
    }) && !limits.vertex_pipeline_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 vertexPipelineStoresAndAtomics required for writable pre-fragment SSBO",
        ));
    }
    Ok(())
}

pub(super) fn validate_ssbo_upload_slice<'a>(
    ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    stage: ShaderStage,
    descriptor_binding: u32,
) -> Res<(&'a [u8], u64)> {
    let data = ssbos
        .iter()
        .find(|(st, bnd, _)| *st == stage && *bnd == descriptor_binding)
        .map(|(_, _, bytes)| *bytes)
        .ok_or(E::RecorderStateViolation("missing_ssbo_binding"))?;
    let len_u64 = u64::try_from(data.len())
        .map_err(|_| E::RecorderStateViolation("ssbo_buffer_size_overflow"))?;
    if len_u64 == 0 || len_u64 > MAX_SSBO_BIND_RANGE {
        return Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"));
    }
    Ok((data, len_u64))
}

pub(super) fn ssbo_write_memory_barrier() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::HOST)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::HOST_READ,
        )
}

pub(super) fn cmd_ssbo_write_barrier_if_needed(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    ssbos: &[(u32, bool, usize, VkBufferEntry)],
) {
    if !ssbos.iter().any(|(_, writable, _, _)| *writable) {
        return;
    }
    let mem_barrier = [ssbo_write_memory_barrier()];
    let dep_info = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use ash::vk::Handle as _;

    #[test]
    fn compact_cbuf_table_validates_duplicates_and_high_slots() {
        let b0 = [1u8; 16];
        let b1 = [2u8; 32];
        let b_high = [3u8; 16];
        let cbufs = [
            (ShaderStage::Vertex, 0u32, &b0[..]),
            (ShaderStage::Fragment, 5u32, &b1[..]),
            (ShaderStage::Fragment, 24u32, &b_high[..]),
        ];
        let ids = [10u64, 20u64, 30u64];
        let table = validate_cbufs_compact(CbufSlices::Raw(&cbufs)).expect("valid cbufs");
        assert_eq!(
            lookup_cbuf_compact(&table, CbufSlices::Raw(&cbufs), &ids, ShaderStage::Vertex, 0),
            Some((&b0[..], 10))
        );
        assert_eq!(
            lookup_cbuf_compact(
                &table,
                CbufSlices::Raw(&cbufs),
                &ids,
                ShaderStage::Fragment,
                5
            ),
            Some((&b1[..], 20))
        );
        assert_eq!(
            lookup_cbuf_compact(
                &table,
                CbufSlices::Raw(&cbufs),
                &ids,
                ShaderStage::Fragment,
                24
            ),
            Some((&b_high[..], 30))
        );
        assert_eq!(
            lookup_cbuf_compact(&table, CbufSlices::Raw(&cbufs), &ids, ShaderStage::Vertex, 5),
            None
        );

        let dup = [
            (ShaderStage::Vertex, 2u32, &b0[..]),
            (ShaderStage::Vertex, 2u32, &b1[..]),
        ];
        assert!(validate_cbufs_compact(CbufSlices::Raw(&dup)).is_err());

        let dup_high = [
            (ShaderStage::Fragment, 24u32, &b0[..]),
            (ShaderStage::Fragment, 24u32, &b1[..]),
        ];
        assert!(validate_cbufs_compact(CbufSlices::Raw(&dup_high)).is_err());

        let compute = [(ShaderStage::Compute, 0u32, &b0[..])];
        assert!(validate_cbufs_compact(CbufSlices::Raw(&compute)).is_err());
    }

    #[test]
    fn uniform_keep_and_desc_set_caches_hit_and_clear_cleanly() {
        let mut ucache = UniformKeepCache::new();
        let b1 = vk::Buffer::from_raw(100);
        let b2 = vk::Buffer::from_raw(200);
        ucache.insert(7, 64, (b1, 256));
        ucache.insert(71, 64, (b2, 512)); // Same low-6-bit slot as 7 if naive; exercises direct+map.
        assert_eq!(ucache.get(7, 64), Some((b1, 256)));
        assert_eq!(ucache.get(71, 64), Some((b2, 512)));
        assert_eq!(ucache.get(7, 128), None);
        ucache.clear();
        assert_eq!(ucache.get(7, 64), None);
        assert_eq!(ucache.get(71, 64), None);

        let mut dcache = DescSetCache::default();
        let layout = vk::PipelineLayout::from_raw(1);
        let bufs_a = [(
            0u32,
            vk::DescriptorBufferInfo::default()
                .buffer(b1)
                .offset(0)
                .range(64),
        )];
        let bufs_b = [(
            0u32,
            vk::DescriptorBufferInfo::default()
                .buffer(b2)
                .offset(0)
                .range(128),
        )];
        let ha = DescSetCacheKey::hash_infos(layout, &bufs_a, &[], &[], &[]);
        let hb = DescSetCacheKey::hash_infos(layout, &bufs_b, &[], &[], &[]);
        let set_a = vk::DescriptorSet::from_raw(11);
        let set_b = vk::DescriptorSet::from_raw(22);
        assert_eq!(dcache.get_hit(ha, layout, &bufs_a, &[], &[], &[]), None);
        dcache.insert_from_infos(ha, layout, &bufs_a, &[], &[], &[], set_a);
        dcache.insert_from_infos(hb, layout, &bufs_b, &[], &[], &[], set_b);
        // Alternating hits exercise both `last_idx` fast path and bucket lookup.
        assert_eq!(
            dcache.get_hit(hb, layout, &bufs_b, &[], &[], &[]),
            Some(set_b)
        );
        assert_eq!(
            dcache.get_hit(ha, layout, &bufs_a, &[], &[], &[]),
            Some(set_a)
        );
        assert_eq!(
            dcache.get_hit(ha, layout, &bufs_a, &[], &[], &[]),
            Some(set_a)
        );
        dcache.clear();
        assert_eq!(dcache.get_hit(ha, layout, &bufs_a, &[], &[], &[]), None);

        // Single-field mismatches (pipe_layout, binding, buffer, offset, range, image_view,
        // sampler, image_layout) plus non-empty SSBO/storage-image slices must all miss.
        let ssbos_a = [(
            1u32,
            vk::DescriptorBufferInfo::default()
                .buffer(b1)
                .offset(16)
                .range(256),
        )];
        let view_a = vk::ImageView::from_raw(100);
        let view_b = vk::ImageView::from_raw(101);
        let samp_a = vk::Sampler::from_raw(200);
        let samp_b = vk::Sampler::from_raw(201);
        let imgs_a = [(
            2u32,
            vk::DescriptorImageInfo::default()
                .image_view(view_a)
                .sampler(samp_a)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        )];
        let simgs_a = [(
            3u32,
            vk::DescriptorImageInfo::default()
                .image_view(view_b)
                .sampler(vk::Sampler::null())
                .image_layout(vk::ImageLayout::GENERAL),
        )];
        let h_full = dcache
            .get_hit_or_compute_hash(layout, &bufs_a, &ssbos_a, &imgs_a, &simgs_a)
            .unwrap_err();
        assert_ne!(h_full, ha);
        dcache.insert_from_infos(h_full, layout, &bufs_a, &ssbos_a, &imgs_a, &simgs_a, set_a);
        // L0 consecutive hit without needing hash equality check.
        assert_eq!(
            dcache.get_hit_or_compute_hash(layout, &bufs_a, &ssbos_a, &imgs_a, &simgs_a),
            Ok(set_a)
        );
        // Mutate each field one at a time -> must miss.
        assert!(
            dcache
                .get_hit_or_compute_hash(
                    vk::DescriptorSetLayout::from_raw(2),
                    &bufs_a,
                    &ssbos_a,
                    &imgs_a,
                    &simgs_a,
                )
                .is_err()
        );
        let ssbos_diff_off = [(
            1u32,
            vk::DescriptorBufferInfo::default()
                .buffer(b1)
                .offset(32)
                .range(256),
        )];
        assert!(
            dcache
                .get_hit_or_compute_hash(layout, &bufs_a, &ssbos_diff_off, &imgs_a, &simgs_a)
                .is_err()
        );
        let imgs_diff_samp = [(
            2u32,
            vk::DescriptorImageInfo::default()
                .image_view(view_a)
                .sampler(samp_b)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        )];
        assert!(
            dcache
                .get_hit_or_compute_hash(layout, &bufs_a, &ssbos_a, &imgs_diff_samp, &simgs_a)
                .is_err()
        );
        let simgs_diff_layout = [(
            3u32,
            vk::DescriptorImageInfo::default()
                .image_view(view_b)
                .sampler(vk::Sampler::null())
                .image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        )];
        assert!(
            dcache
                .get_hit_or_compute_hash(layout, &bufs_a, &ssbos_a, &imgs_a, &simgs_diff_layout)
                .is_err()
        );
    }
}
