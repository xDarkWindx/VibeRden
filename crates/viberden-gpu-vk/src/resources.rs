//! Vulkan 1.3+ device buffers, color images, and `SyntheticColoredQuad` graphics pipeline
//! (`unsafe-island`, `docs/architecture.md` §8.2, §8.4).
//!
//! All handles (`ash::vk::*`) remain `pub(crate)`; every `unsafe` block holds at most one
//! operation with an explicit `// SAFETY:` invariant.

use std::collections::HashMap;
use std::ops::BitOr;
use std::ptr;
use std::sync::{Arc, PoisonError};

use ash::vk::{self, MemoryPropertyFlags as Mpf};
use viberden_gpu_core::{PixelFormat, QUAD_VERTEX_STRIDE_BYTES};

use crate::VkBackendError as E;
use crate::context::{VkContextHandles, VkHeadlessContext};
use crate::context_probe::vk_err;
use crate::shaders::{QUAD_FRAG_SPV, QUAD_VERT_SPV, validate_spirv_words};

type Res<T> = Result<T, E>;

pub(crate) fn dev_handles(ctx: &VkHeadlessContext) -> Res<(&VkContextHandles, &Arc<ash::Device>)> {
    let h = ctx.handles()?;
    Ok((h, h.device()?))
}

fn scan_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    required: Mpf,
) -> Option<u32> {
    let count = usize::try_from(mem_props.memory_type_count)
        .unwrap_or(0)
        .min(mem_props.memory_types.len());
    for (idx, mt) in mem_props.memory_types.iter().take(count).enumerate() {
        let Ok(i) = u32::try_from(idx) else { break };
        let bit = 1_u32.checked_shl(i).unwrap_or(0);
        if (type_filter & bit) != 0 && mt.property_flags.contains(required) {
            return Some(i);
        }
    }
    None
}

/// Pure memory-type selector over `VkPhysicalDeviceMemoryProperties`, with optional `HOST_VISIBLE` fallback.
pub(crate) fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    required: Mpf,
    allow_host_fallback: bool,
) -> Res<u32> {
    if let Some(i) = scan_memory_type(mem_props, type_filter, required) {
        return Ok(i);
    }
    if allow_host_fallback
        && let Some(i) = scan_memory_type(mem_props, type_filter, Mpf::HOST_VISIBLE)
    {
        return Ok(i);
    }
    Err(vk_err(
        "find_memory_type",
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
    ))
}

/// Pure memory-type selector over `VkPhysicalDeviceMemoryProperties` that prefers `preferred`
/// flags and falls back to `required` (with optional `HOST_VISIBLE` fallback).
pub(crate) fn find_memory_type_preferred(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    preferred: Mpf,
    required: Mpf,
    allow_host_fallback: bool,
) -> Res<u32> {
    if let Some(i) = scan_memory_type(mem_props, type_filter, preferred) {
        return Ok(i);
    }
    find_memory_type(mem_props, type_filter, required, allow_host_fallback)
}

fn is_host_coherent_mapping(requested: Mpf, allocated: Mpf) -> bool {
    let required = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    requested.contains(required) && allocated.contains(required)
}

const fn valid_image_extent(width: u32, height: u32, max_dim: u32) -> bool {
    width > 0 && height > 0 && width <= max_dim && height <= max_dim
}

fn scan_memory_type_excluding(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    required: Mpf,
    exclude_flag: Mpf,
    exclude_idx: u32,
) -> Option<u32> {
    let count = usize::try_from(mem_props.memory_type_count)
        .unwrap_or(0)
        .min(mem_props.memory_types.len());
    for (idx, mt) in mem_props.memory_types.iter().take(count).enumerate() {
        let Ok(i) = u32::try_from(idx) else { break };
        if i == exclude_idx {
            continue;
        }
        let bit = 1_u32.checked_shl(i).unwrap_or(0);
        if (type_filter & bit) != 0
            && mt.property_flags.contains(required)
            && (exclude_flag.is_empty() || !mt.property_flags.contains(exclude_flag))
        {
            return Some(i);
        }
    }
    None
}

pub(crate) fn alloc_mem_preferred(
    h: &VkContextHandles,
    dev: &ash::Device,
    req: vk::MemoryRequirements,
    preferred: Mpf,
    required: Mpf,
    allow_fallback: bool,
) -> Res<(vk::DeviceMemory, Mpf)> {
    if req.size == 0 {
        return Err(vk_err(
            "vkAllocateMemory",
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        ));
    }
    let idx = find_memory_type_preferred(
        &h.memory_properties,
        req.memory_type_bits,
        preferred,
        required,
        allow_fallback,
    )?;
    let allocated_flags = usize::try_from(idx)
        .ok()
        .and_then(|i| h.memory_properties.memory_types.get(i))
        .map_or(Mpf::empty(), |mt| mt.property_flags);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(idx);
    let refused = |code: vk::Result| E::MemoryAllocation {
        size_bytes: req.size,
        flags: allocated_flags.as_raw(),
        code: code.as_raw(),
    };
    match h.allocate_memory(dev, &info) {
        Ok(memory) => Ok((memory, allocated_flags)),
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if allow_fallback => {
            // Spill to a non-DEVICE_LOCAL host-visible heap when VRAM is temporarily full.
            let fallback_idx = scan_memory_type_excluding(
                &h.memory_properties,
                req.memory_type_bits,
                Mpf::HOST_VISIBLE,
                Mpf::DEVICE_LOCAL,
                idx,
            )
            .or_else(|| {
                scan_memory_type_excluding(
                    &h.memory_properties,
                    req.memory_type_bits,
                    Mpf::HOST_VISIBLE,
                    Mpf::empty(),
                    idx,
                )
            });
            if let Some(fb_idx) = fallback_idx {
                let fb_flags = usize::try_from(fb_idx)
                    .ok()
                    .and_then(|i| h.memory_properties.memory_types.get(i))
                    .map_or(Mpf::empty(), |mt| mt.property_flags);
                let fb_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(fb_idx);
                if let Ok(memory) = h.allocate_memory(dev, &fb_info) {
                    return Ok((memory, fb_flags));
                }
            }
            Err(refused(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
        }
        Err(e) => Err(refused(e)),
    }
}

fn alloc_mem(
    h: &VkContextHandles,
    dev: &ash::Device,
    req: vk::MemoryRequirements,
    flags: Mpf,
    allow_fallback: bool,
) -> Res<(vk::DeviceMemory, Mpf)> {
    alloc_mem_preferred(h, dev, req, flags, flags, allow_fallback)
}

fn checked_host_map(host_coherent: bool, len: usize, cap: u64, reason: &'static str) -> Res<u64> {
    if !host_coherent {
        return Err(E::ReadbackError(String::from("buffer_not_host_coherent")));
    }
    let n = u64::try_from(len).map_err(|_| E::ReadbackError(String::from(reason)))?;
    if n > cap {
        return Err(E::ReadbackError(String::from(reason)));
    }
    Ok(n)
}

const MEMORY_SUBALLOC_MAX_BYTES: u64 = 16 * 1024 * 1024;
const SURFACE_SUBALLOC_MAX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_EMPTY_SLABS_PER_BUCKET: usize = 1;

const POOL_KIND_BUFFER: u8 = 0;
const POOL_KIND_TEXTURE: u8 = 1;
const POOL_KIND_SURFACE: u8 = 2;

/// Size-class bucket `(class_id, slab_bytes)` so tiny textures, medium streaming textures, and
/// large render targets never pin each other's slabs from reaching `live_allocs == 0`.
const fn slab_class_and_size(pool_kind: u8, size: u64) -> (u8, u64) {
    if pool_kind == POOL_KIND_SURFACE {
        if size <= 256 * 1024 {
            (0, 8 * 1024 * 1024)
        } else if size <= 1024 * 1024 {
            (1, 16 * 1024 * 1024)
        } else if size <= 4 * 1024 * 1024 {
            (2, 16 * 1024 * 1024)
        } else if size <= 8 * 1024 * 1024 {
            (3, 32 * 1024 * 1024)
        } else if size <= 16 * 1024 * 1024 {
            (4, 32 * 1024 * 1024)
        } else {
            (5, 64 * 1024 * 1024)
        }
    } else if size <= 256 * 1024 {
        (0, 16 * 1024 * 1024)
    } else if size <= 4 * 1024 * 1024 {
        (1, 32 * 1024 * 1024)
    } else {
        (2, 32 * 1024 * 1024)
    }
}

fn align_up_u64(v: u64, align: u64) -> Option<u64> {
    v.checked_next_multiple_of(align.max(1))
}

/// Handle to a Vulkan memory allocation (either sub-allocated inside a size-classed session slab
/// or dedicated for oversized resources). Must be freed via [`free_mem_alloc`] before teardown.
pub(crate) struct VkMemAlloc {
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) flags: Mpf,
    pub(crate) mapped_ptr: Option<ptr::NonNull<u8>>,
    mem_type: u32,
    pool_kind: u8,
    size_class: u8,
    slab_id: Option<u32>,
}

// SAFETY: `VkMemAlloc` is uniquely owned; `mapped_ptr` points into a persistent Vulkan device
// memory mapping whose lifetime is bounded by `VkDeviceMemory`/`VkMemoryPool` and is never
// dereferenced concurrently once moved to a teardown thread after GPU completion.
unsafe impl Send for VkMemAlloc {}

struct SlabBlock {
    id: u32,
    memory: vk::DeviceMemory,
    flags: Mpf,
    mapped_base: Option<usize>,
    free_spans: Vec<(u64, u64)>,
    free_bytes: u64,
    live_allocs: u32,
}

impl SlabBlock {
    fn has_fit(&self, size: u64, align: u64) -> bool {
        if self.free_bytes < size {
            return false;
        }
        for &(start, len) in &self.free_spans {
            if len < size {
                continue;
            }
            if let Some(end) = start.checked_add(len)
                && let Some(aligned) = align_up_u64(start, align)
                && let Some(alloc_end) = aligned.checked_add(size)
                && alloc_end <= end
            {
                return true;
            }
        }
        false
    }

    fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        if self.free_bytes < size {
            return None;
        }
        for (idx, &(start, len)) in self.free_spans.iter().enumerate() {
            if len < size {
                continue;
            }
            let end = start.checked_add(len)?;
            let aligned = align_up_u64(start, align)?;
            let alloc_end = aligned.checked_add(size)?;
            if alloc_end <= end {
                let pre = aligned.saturating_sub(start);
                let post = end.saturating_sub(alloc_end);
                let left = (pre > 0).then_some((start, pre));
                let right = (post > 0).then_some((alloc_end, post));
                drop(
                    self.free_spans
                        .splice(idx..=idx, left.into_iter().chain(right)),
                );
                self.free_bytes = self.free_bytes.saturating_sub(size);
                self.live_allocs = self.live_allocs.saturating_add(1);
                return Some(aligned);
            }
        }
        None
    }

    fn free_span(&mut self, offset: u64, size: u64) {
        self.live_allocs = self.live_allocs.saturating_sub(1);
        self.free_bytes = self.free_bytes.saturating_add(size);
        let pos = self.free_spans.partition_point(|&(s, _)| s < offset);
        let end = offset.saturating_add(size);
        let next_len = self
            .free_spans
            .get(pos)
            .filter(|&&(start, _)| start == end)
            .map(|&(_, len)| len);
        let prev_start = pos
            .checked_sub(1)
            .and_then(|prev| self.free_spans.get(prev))
            .filter(|&&(start, len)| start.saturating_add(len) == offset)
            .map(|&(start, _)| start);
        let first = pos.saturating_sub(usize::from(prev_start.is_some()));
        let last = pos.saturating_add(usize::from(next_len.is_some()));
        let merged_start = prev_start.unwrap_or(offset);
        let merged_end = end.saturating_add(next_len.unwrap_or(0));
        let merged = (merged_start, merged_end.saturating_sub(merged_start));
        drop(self.free_spans.splice(first..last, [merged]));
    }
}

/// Per-session Vulkan slab sub-allocator separated by `(memory_type_index, pool_kind, size_class)`
/// so buffers and optimal images never alias `bufferImageGranularity` pages, long-lived textures
/// never pin churning surface slabs, and WDDM stays far below its `vkAllocateMemory` handle limit.
#[derive(Default)]
pub(crate) struct VkMemoryPool {
    next_slab_id: u32,
    buckets: HashMap<(u32, u8, u8), Vec<SlabBlock>>,
}

impl VkMemoryPool {
    pub(crate) fn destroy_all(&mut self, dev: &ash::Device) {
        for (_, blocks) in self.buckets.drain() {
            for block in blocks {
                if block.mapped_base.is_some() {
                    // SAFETY: Session teardown after `vkDeviceWaitIdle`; slab is persistently mapped.
                    unsafe { dev.unmap_memory(block.memory) };
                }
                // SAFETY: Session teardown after `vkDeviceWaitIdle`; all child objects are destroyed.
                unsafe { dev.free_memory(block.memory, None) };
            }
        }
    }

    /// Releases every cached empty slab (`live_allocs == 0`) across all buckets to reclaim VRAM
    /// before failing or spilling on `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
    fn release_all_empty_slabs(&mut self, dev: &ash::Device) -> bool {
        let mut freed_any = false;
        for blocks in self.buckets.values_mut() {
            let mut idx = 0;
            while idx < blocks.len() {
                if blocks[idx].live_allocs == 0 {
                    let removed = blocks.swap_remove(idx);
                    if removed.mapped_base.is_some() {
                        // SAFETY: `live_allocs == 0`, so no GPU or host references remain in this slab.
                        unsafe { dev.unmap_memory(removed.memory) };
                    }
                    // SAFETY: `live_allocs == 0`, all child objects in this slab were already destroyed.
                    unsafe { dev.free_memory(removed.memory, None) };
                    freed_any = true;
                } else {
                    idx += 1;
                }
            }
        }
        freed_any
    }

    /// Bytes of the shared allocations on the card that nobody has.
    pub(crate) fn unused_on_card(&self) -> u64 {
        let blocks = self.buckets.values().flatten();
        blocks
            .filter(|block| block.flags.contains(Mpf::DEVICE_LOCAL))
            .map(|block| block.free_bytes)
            .sum()
    }

    fn try_suballoc_existing(
        &mut self,
        mem_type: u32,
        pool_kind: u8,
        size_class: u8,
        size: u64,
        align: u64,
    ) -> Option<VkMemAlloc> {
        let blocks = self.buckets.get_mut(&(mem_type, pool_kind, size_class))?;
        // Prefer the most-occupied non-empty slab that fits (best-fit packing) so sparse slabs
        // drain to `live_allocs == 0` and call `vkFreeMemory` instead of holding unused VRAM.
        let mut best_non_empty: Option<(usize, u64)> = None;
        let mut first_empty: Option<usize> = None;
        for (idx, block) in blocks.iter().enumerate() {
            if block.free_bytes < size {
                continue;
            }
            if block.live_allocs == 0 {
                if first_empty.is_none() && block.has_fit(size, align) {
                    first_empty = Some(idx);
                }
                continue;
            }
            if best_non_empty.is_some_and(|(_, best_free)| block.free_bytes >= best_free) {
                continue;
            }
            if block.has_fit(size, align) {
                best_non_empty = Some((idx, block.free_bytes));
            }
        }
        let chosen = best_non_empty.map(|(i, _)| i).or(first_empty)?;
        let block = blocks.get_mut(chosen)?;
        let offset = block.try_alloc(size, align)?;
        let mapped_ptr = block.mapped_base.and_then(|base| {
            let off_usize = usize::try_from(offset).ok()?;
            ptr::NonNull::new(base.checked_add(off_usize)? as *mut u8)
        });
        Some(VkMemAlloc {
            memory: block.memory,
            offset,
            size,
            flags: block.flags,
            mapped_ptr,
            mem_type,
            pool_kind,
            size_class,
            slab_id: Some(block.id),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "slab allocation takes memory type, kind, size class, slab size, and alignment"
    )]
    fn allocate_new_slab(
        &mut self,
        h: &VkContextHandles,
        dev: &ash::Device,
        mem_type: u32,
        pool_kind: u8,
        size_class: u8,
        slab_size: u64,
        size: u64,
        align: u64,
    ) -> Result<VkMemAlloc, vk::Result> {
        let flags = usize::try_from(mem_type)
            .ok()
            .and_then(|i| h.memory_properties.memory_types.get(i))
            .map_or(Mpf::empty(), |mt| mt.property_flags);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(slab_size)
            .memory_type_index(mem_type);
        let memory = h.allocate_memory(dev, &info)?;
        let host_coherent = pool_kind == POOL_KIND_BUFFER
            && flags.contains(Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT));
        let mapped_base = if host_coherent {
            // SAFETY: `memory` was just allocated with `HOST_VISIBLE | HOST_COHERENT` and is unmapped.
            match unsafe { dev.map_memory(memory, 0, slab_size, vk::MemoryMapFlags::empty()) } {
                Ok(raw) => Some(raw as usize),
                Err(e) => {
                    // SAFETY: Mapping failed; `memory` has no bound objects.
                    unsafe { dev.free_memory(memory, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        self.next_slab_id = self.next_slab_id.wrapping_add(1);
        let id = self.next_slab_id;
        let mut block = SlabBlock {
            id,
            memory,
            flags,
            mapped_base,
            free_spans: vec![(0, slab_size)],
            free_bytes: slab_size,
            live_allocs: 0,
        };
        let Some(offset) = block.try_alloc(size, align) else {
            if block.mapped_base.is_some() {
                // SAFETY: `memory` was mapped above and has no references.
                unsafe { dev.unmap_memory(memory) };
            }
            // SAFETY: `memory` has no bound objects.
            unsafe { dev.free_memory(memory, None) };
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        };
        let mapped_ptr = block.mapped_base.and_then(|base| {
            let off_usize = usize::try_from(offset).ok()?;
            ptr::NonNull::new(base.checked_add(off_usize)? as *mut u8)
        });
        self.buckets
            .entry((mem_type, pool_kind, size_class))
            .or_default()
            .push(block);
        Ok(VkMemAlloc {
            memory,
            offset,
            size,
            flags,
            mapped_ptr,
            mem_type,
            pool_kind,
            size_class,
            slab_id: Some(id),
        })
    }

    fn free_slab_alloc(&mut self, alloc: &VkMemAlloc, slab_id: u32) -> Option<(vk::DeviceMemory, bool)> {
        let blocks =
            self.buckets
                .get_mut(&(alloc.mem_type, alloc.pool_kind, alloc.size_class))?;
        let pos = blocks.iter().position(|b| b.id == slab_id)?;
        let block = blocks.get_mut(pos)?;
        block.free_span(alloc.offset, alloc.size);
        if block.live_allocs == 0 {
            let empty_count = blocks.iter().filter(|b| b.live_allocs == 0).count();
            if empty_count > MAX_EMPTY_SLABS_PER_BUCKET {
                let removed = blocks.swap_remove(pos);
                return Some((removed.memory, removed.mapped_base.is_some()));
            }
        }
        None
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the memory type choice or the pool"
)]
pub(crate) fn alloc_pooled_mem(
    h: &VkContextHandles,
    dev: &ash::Device,
    req: vk::MemoryRequirements,
    preferred: Mpf,
    required: Mpf,
    allow_fallback: bool,
    is_image: bool,
    want_host_map: bool,
) -> Res<VkMemAlloc> {
    let pool_kind = if is_image {
        POOL_KIND_TEXTURE
    } else {
        POOL_KIND_BUFFER
    };
    alloc_pooled_mem_kind(
        h,
        dev,
        req,
        preferred,
        required,
        allow_fallback,
        pool_kind,
        want_host_map,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the memory type choice or the pool"
)]
fn alloc_pooled_mem_kind(
    h: &VkContextHandles,
    dev: &ash::Device,
    req: vk::MemoryRequirements,
    preferred: Mpf,
    required: Mpf,
    allow_fallback: bool,
    pool_kind: u8,
    want_host_map: bool,
) -> Res<VkMemAlloc> {
    if req.size == 0 {
        return Err(vk_err(
            "vkAllocateMemory",
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        ));
    }
    let idx = find_memory_type_preferred(
        &h.memory_properties,
        req.memory_type_bits,
        preferred,
        required,
        allow_fallback,
    )?;
    let max_suballoc = if pool_kind == POOL_KIND_SURFACE {
        SURFACE_SUBALLOC_MAX_BYTES
    } else {
        MEMORY_SUBALLOC_MAX_BYTES
    };
    if req.size <= max_suballoc {
        let align = req.alignment.max(1);
        let (size_class, slab_size) = slab_class_and_size(pool_kind, req.size);
        let mut pool = h.memory_pool.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(a) = pool.try_suballoc_existing(idx, pool_kind, size_class, req.size, align) {
            return Ok(a);
        }
        let mut slab_res = pool.allocate_new_slab(
            h, dev, idx, pool_kind, size_class, slab_size, req.size, align,
        );
        if matches!(slab_res, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
            && pool.release_all_empty_slabs(dev)
        {
            slab_res = pool.allocate_new_slab(
                h, dev, idx, pool_kind, size_class, slab_size, req.size, align,
            );
        }
        match slab_res {
            Ok(a) => return Ok(a),
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if allow_fallback => {
                let fb_idx = scan_memory_type_excluding(
                    &h.memory_properties,
                    req.memory_type_bits,
                    Mpf::HOST_VISIBLE,
                    Mpf::DEVICE_LOCAL,
                    idx,
                )
                .or_else(|| {
                    scan_memory_type_excluding(
                        &h.memory_properties,
                        req.memory_type_bits,
                        Mpf::HOST_VISIBLE,
                        Mpf::empty(),
                        idx,
                    )
                });
                if let Some(fb) = fb_idx {
                    if let Some(a) =
                        pool.try_suballoc_existing(fb, pool_kind, size_class, req.size, align)
                    {
                        return Ok(a);
                    }
                    if let Ok(a) = pool.allocate_new_slab(
                        h, dev, fb, pool_kind, size_class, slab_size, req.size, align,
                    ) {
                        return Ok(a);
                    }
                }
            }
            Err(_) => {}
        }
        drop(pool);
    }
    let (memory, flags) = match alloc_mem_preferred(h, dev, req, preferred, required, allow_fallback)
    {
        Ok(pair) => pair,
        Err(E::MemoryAllocation { code, .. })
            if code == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw() =>
        {
            let freed = {
                let mut pool = h.memory_pool.lock().unwrap_or_else(PoisonError::into_inner);
                pool.release_all_empty_slabs(dev)
            };
            if freed {
                alloc_mem_preferred(h, dev, req, preferred, required, allow_fallback)?
            } else {
                return Err(E::MemoryAllocation {
                    size_bytes: req.size,
                    flags: preferred.as_raw(),
                    code,
                });
            }
        }
        Err(e) => return Err(e),
    };
    let mapped_ptr = if want_host_map && is_host_coherent_mapping(required, flags) {
        // SAFETY: `memory` is a freshly allocated dedicated `HOST_VISIBLE | HOST_COHERENT` block.
        let raw = match unsafe { dev.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty()) }
        {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: Mapping failed; `memory` has no bound objects.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkMapMemory", e));
            }
        };
        ptr::NonNull::new(raw.cast::<u8>())
    } else {
        None
    };
    Ok(VkMemAlloc {
        memory,
        offset: 0,
        size: req.size,
        flags,
        mapped_ptr,
        mem_type: idx,
        pool_kind,
        size_class: 0,
        slab_id: None,
    })
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "takes the allocation so that nothing can use it after the free"
)]
pub(crate) fn free_mem_alloc_raw(
    dev: &ash::Device,
    pool: &std::sync::Mutex<VkMemoryPool>,
    alloc: VkMemAlloc,
) {
    if let Some(slab_id) = alloc.slab_id {
        let detached = {
            let mut guard = pool.lock().unwrap_or_else(PoisonError::into_inner);
            guard.free_slab_alloc(&alloc, slab_id)
        };
        if let Some((memory, mapped)) = detached {
            if mapped {
                // SAFETY: `live_allocs == 0`, so no GPU or host references remain in this slab.
                unsafe { dev.unmap_memory(memory) };
            }
            // SAFETY: `live_allocs == 0`, all child objects in this slab were already destroyed.
            unsafe { dev.free_memory(memory, None) };
        }
    } else {
        if alloc.mapped_ptr.is_some() {
            // SAFETY: Dedicated allocation was persistently mapped and has no live GPU/host users.
            unsafe { dev.unmap_memory(alloc.memory) };
        }
        // SAFETY: Dedicated allocation has no bound objects remaining.
        unsafe { dev.free_memory(alloc.memory, None) };
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "takes the allocation so that nothing can use it after the free"
)]
pub(crate) fn free_mem_alloc(h: &VkContextHandles, dev: &ash::Device, alloc: VkMemAlloc) {
    free_mem_alloc_raw(dev, &h.memory_pool, alloc);
}

/// Device buffer paired with its pooled/dedicated `VkMemAlloc` and optional persistent host mapping.
pub(crate) struct VkBufferEntry {
    pub(crate) buffer: vk::Buffer,
    alloc: VkMemAlloc,
    pub(crate) size_bytes: u64,
    host_coherent: bool,
    mapped_ptr: Option<ptr::NonNull<u8>>,
}

// SAFETY: `VkBufferEntry` is uniquely owned; `mapped_ptr` points into `self.alloc`'s persistent
// Vulkan mapping and is only accessed via `&self`/`&mut self` or released during teardown.
unsafe impl Send for VkBufferEntry {}

impl VkBufferEntry {
    pub(crate) fn create_with_preferred(
        ctx: &VkHeadlessContext,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
        preferred_flags: vk::MemoryPropertyFlags,
        required_flags: vk::MemoryPropertyFlags,
        allow_host_fallback: bool,
    ) -> Res<Self> {
        if size_bytes == 0 {
            return Err(E::RecorderStateViolation("create_buffer_zero_size"));
        }
        let (h, dev) = dev_handles(ctx)?;
        let info = vk::BufferCreateInfo::default()
            .size(size_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `dev` is live and `size_bytes > 0` satisfies VUID-VkBufferCreateInfo-size-00912.
        let buffer =
            unsafe { dev.create_buffer(&info, None) }.map_err(|e| vk_err("vkCreateBuffer", e))?;
        // SAFETY: `dev` and `buffer` are live handles.
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let want_host_map = required_flags.contains(Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT));
        let alloc = match alloc_pooled_mem(
            h,
            dev,
            req,
            preferred_flags,
            required_flags,
            allow_host_fallback,
            false,
            want_host_map,
        ) {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: `buffer` is unbound and no GPU work references it.
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: `buffer` and `alloc.memory` at `alloc.offset` were allocated with matching requirements.
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, alloc.memory, alloc.offset) } {
            free_mem_alloc(h, dev, alloc);
            // SAFETY: Binding failed; `buffer` is unreferenced.
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(vk_err("vkBindBufferMemory", e));
        }
        let host_coherent = is_host_coherent_mapping(required_flags, alloc.flags);
        let mapped_ptr = if host_coherent {
            alloc.mapped_ptr
        } else {
            None
        };
        Ok(Self {
            buffer,
            alloc,
            size_bytes,
            host_coherent,
            mapped_ptr,
        })
    }

    #[inline]
    pub(crate) const fn mapped_ptr(&self) -> Option<ptr::NonNull<u8>> {
        self.mapped_ptr
    }

    pub(crate) fn create(
        ctx: &VkHeadlessContext,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
        allow_host_fallback: bool,
    ) -> Res<Self> {
        Self::create_with_preferred(
            ctx,
            size_bytes,
            usage,
            mem_flags,
            mem_flags,
            allow_host_fallback,
        )
    }

    /// Allocates a host-coherent readback buffer, preferring `HOST_CACHED` when available.
    pub(crate) fn create_readback(
        ctx: &VkHeadlessContext,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> Res<Self> {
        let required = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let preferred = required.bitor(Mpf::HOST_CACHED);
        Self::create_with_preferred(ctx, size_bytes, usage, preferred, required, false)
    }

    pub(crate) fn write_host_at(&self, offset: u64, bytes: &[u8]) -> Res<()> {
        let len_u64 = checked_host_map(
            self.host_coherent,
            bytes.len(),
            self.size_bytes,
            "write_exceeds_buffer",
        )?;
        let end = offset
            .checked_add(len_u64)
            .ok_or_else(|| E::ReadbackError(String::from("write_exceeds_buffer")))?;
        if end > self.size_bytes {
            return Err(E::ReadbackError(String::from("write_exceeds_buffer")));
        }
        let Some(base) = self.mapped_ptr else {
            return Err(E::ReadbackError(String::from("buffer_not_host_coherent")));
        };
        if bytes.is_empty() {
            return Ok(());
        }
        let off_usize = usize::try_from(offset)
            .map_err(|_| E::ReadbackError(String::from("write_exceeds_buffer")))?;
        // SAFETY: `offset + bytes.len() <= self.size_bytes`, so `base.as_ptr().add(off_usize)`
        // stays within the persistently mapped host-coherent allocation.
        let dst = unsafe { base.as_ptr().add(off_usize) };
        // SAFETY: `dst` covers `bytes.len()` writable host-coherent bytes, does not overlap
        // `bytes`, and no GPU work accesses `[offset..offset + bytes.len())` concurrently.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        Ok(())
    }

    /// Hot-path counterpart of [`Self::write_host_at`] returning `bool` so callers like
    /// `UboRingBuffer::stage_ubo` avoid error-`String` drop/unwind landing pads on every UBO copy.
    #[inline(always)]
    pub(crate) fn write_host_at_fast(&self, offset: u64, bytes: &[u8]) -> bool {
        if !self.host_coherent {
            return false;
        }
        let Some(base) = self.mapped_ptr else {
            return false;
        };
        let len_u64 = bytes.len() as u64;
        let Some(end) = offset.checked_add(len_u64) else {
            return false;
        };
        if end > self.size_bytes {
            return false;
        }
        if bytes.is_empty() {
            return true;
        }
        let Ok(off_usize) = usize::try_from(offset) else {
            return false;
        };
        // SAFETY: `offset + bytes.len() <= self.size_bytes`, so `base.as_ptr().add(off_usize)`
        // stays within the persistently mapped host-coherent allocation.
        let dst = unsafe { base.as_ptr().add(off_usize) };
        // SAFETY: `dst` covers `bytes.len()` writable host-coherent bytes, does not overlap
        // `bytes`, and no GPU work accesses `[offset..offset + bytes.len())` concurrently.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        true
    }

    pub(crate) fn write_host(&self, _ctx: &VkHeadlessContext, bytes: &[u8]) -> Res<()> {
        self.write_host_at(0, bytes)
    }

    pub(crate) fn read_host_into(&self, len: usize, out: &mut Vec<u8>) -> Res<()> {
        let _len_u64 = checked_host_map(
            self.host_coherent,
            len,
            self.size_bytes,
            "read_exceeds_buffer",
        )?;
        let Some(base) = self.mapped_ptr else {
            return Err(E::ReadbackError(String::from("buffer_not_host_coherent")));
        };
        out.clear();
        if len == 0 {
            return Ok(());
        }
        out.reserve(len);
        // SAFETY: `base` covers `len <= self.size_bytes` readable host-coherent bytes, does not
        // overlap `out` (which has capacity >= `len`), and no GPU work writes concurrently.
        unsafe { ptr::copy_nonoverlapping(base.as_ptr(), out.as_mut_ptr(), len) };
        // SAFETY: `copy_nonoverlapping` initialized all `len` bytes of `out` within its capacity.
        unsafe { out.set_len(len) };
        Ok(())
    }

    pub(crate) fn read_host(&self, _ctx: &VkHeadlessContext, len: usize) -> Res<Vec<u8>> {
        let mut out = Vec::new();
        self.read_host_into(len, &mut out)?;
        Ok(out)
    }

    /// Borrows the persistently mapped host-coherent buffer slice `[0..len)` without allocating.
    /// Caller must ensure all GPU writes to this buffer have completed and been made host-visible.
    pub(crate) fn mapped_slice(&self, len: usize) -> Res<&[u8]> {
        let _len_u64 = checked_host_map(
            self.host_coherent,
            len,
            self.size_bytes,
            "read_exceeds_buffer",
        )?;
        let Some(base) = self.mapped_ptr else {
            return Err(E::ReadbackError(String::from("buffer_not_host_coherent")));
        };
        if len == 0 {
            return Ok(&[]);
        }
        // SAFETY: `base` covers `len <= self.size_bytes` readable host-coherent bytes and caller
        // ensures no concurrent GPU writes overlap this slice.
        Ok(unsafe { std::slice::from_raw_parts(base.as_ptr(), len) })
    }

    pub(crate) fn destroy_raw(
        self,
        dev: &ash::Device,
        pool: &std::sync::Mutex<VkMemoryPool>,
    ) {
        // SAFETY: Caller ensures GPU work referencing `self.buffer` has completed.
        unsafe { dev.destroy_buffer(self.buffer, None) };
        free_mem_alloc_raw(dev, pool, self.alloc);
    }

    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((h, dev)) = dev_handles(ctx) {
            self.destroy_raw(dev, &h.memory_pool);
        }
    }
}

pub(crate) fn create_2d_image_and_mem(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    vk_format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    create_2d_image_and_mem_with_samples(
        ctx,
        width,
        height,
        vk_format,
        usage,
        vk::SampleCountFlags::TYPE_1,
    )
}

pub(crate) fn create_2d_image_and_mem_with_samples(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    vk_format: vk::Format,
    usage: vk::ImageUsageFlags,
    samples: vk::SampleCountFlags,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    create_2d_image_mutable_with_formats(ctx, width, height, vk_format, &[], samples, usage)
}

/// Returns the compatible view format list for sRGB/UNORM aliasing on a single `VkImage`.
pub(crate) const fn compatible_formats_for(format: vk::Format) -> &'static [vk::Format] {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
            &[vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]
        }
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
            &[vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB]
        }
        _ => &[],
    }
}

const MUTABLE_FORMATS_8BIT: &[vk::Format] = &[
    vk::Format::R8_UNORM,
    vk::Format::R8_SNORM,
    vk::Format::R8_UINT,
    vk::Format::R8_SINT,
];

const MUTABLE_FORMATS_16BIT: &[vk::Format] = &[
    vk::Format::R16_SFLOAT,
    vk::Format::R16_UNORM,
    vk::Format::R16_SNORM,
    vk::Format::R16_UINT,
    vk::Format::R16_SINT,
    vk::Format::R8G8_UNORM,
    vk::Format::R8G8_SNORM,
    vk::Format::R8G8_UINT,
    vk::Format::R8G8_SINT,
];

const MUTABLE_FORMATS_32BIT: &[vk::Format] = &[
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R8G8B8A8_SRGB,
    vk::Format::R8G8B8A8_SNORM,
    vk::Format::R8G8B8A8_UINT,
    vk::Format::R8G8B8A8_SINT,
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::B8G8R8A8_SRGB,
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::A2B10G10R10_UINT_PACK32,
    vk::Format::B10G11R11_UFLOAT_PACK32,
    vk::Format::E5B9G9R9_UFLOAT_PACK32,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R16G16_UNORM,
    vk::Format::R16G16_SNORM,
    vk::Format::R16G16_UINT,
    vk::Format::R16G16_SINT,
    vk::Format::R32_SFLOAT,
    vk::Format::R32_UINT,
    vk::Format::R32_SINT,
];

const MUTABLE_FORMATS_64BIT: &[vk::Format] = &[
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::R16G16B16A16_UNORM,
    vk::Format::R16G16B16A16_SNORM,
    vk::Format::R16G16B16A16_UINT,
    vk::Format::R16G16B16A16_SINT,
    vk::Format::R32G32_SFLOAT,
    vk::Format::R32G32_UINT,
    vk::Format::R32G32_SINT,
];

const MUTABLE_FORMATS_128BIT: &[vk::Format] = &[
    vk::Format::R32G32B32A32_SFLOAT,
    vk::Format::R32G32B32A32_UINT,
    vk::Format::R32G32B32A32_SINT,
];

/// Vulkan 1.0+ mandatory `SAMPLED_IMAGE` same-bit-width format compatibility class for zero-copy
/// `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` sampled views on
/// single-sampled resident color surfaces.
pub(crate) const fn mutable_view_formats_for(format: vk::Format) -> &'static [vk::Format] {
    match format {
        vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SINT => MUTABLE_FORMATS_8BIT,
        vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT => MUTABLE_FORMATS_16BIT,
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT => MUTABLE_FORMATS_32BIT,
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => MUTABLE_FORMATS_64BIT,
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => MUTABLE_FORMATS_128BIT,
        _ => compatible_formats_for(format),
    }
}

/// The format of an image that receives the texels of a `surface` image and is viewed as `view`:
/// a copy between images keeps the bits, whatever the two formats call them.
pub(crate) fn copy_format_for_view(surface: vk::Format, view: vk::Format) -> vk::Format {
    if surface == view || compatible_formats_for(surface).contains(&view) {
        surface
    } else {
        view
    }
}

/// Creates a 2D `DEVICE_LOCAL` image with optional `MUTABLE_FORMAT` + `VkImageFormatListCreateInfo`
/// when `compatible_formats.len() > 1` so sRGB/UNORM alias views can share one `VkImage`.
pub(crate) fn create_2d_image_mutable_with_formats(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    sample_count: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    create_2d_array_image_mutable_with_formats(
        ctx,
        width,
        height,
        1,
        vk_format,
        compatible_formats,
        sample_count,
        usage,
    )
}

/// Creates a 2D or 2D-array `DEVICE_LOCAL` image with optional `MUTABLE_FORMAT` +
/// `VkImageFormatListCreateInfo` when `compatible_formats.len() > 1`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors VkImageCreateInfo parameters for resident 2D/Array2D surfaces"
)]
pub(crate) fn create_2d_array_image_mutable_with_formats(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    array_layers: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    sample_count: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    create_2d_mip_array_image_mutable_with_formats(
        ctx,
        width,
        height,
        1,
        array_layers,
        vk_format,
        compatible_formats,
        sample_count,
        usage,
    )
}

/// Creates a 2D or 2D-array `DEVICE_LOCAL` image with explicit `mip_levels` and optional
/// `MUTABLE_FORMAT` + `VkImageFormatListCreateInfo` when `compatible_formats.len() > 1`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors VkImageCreateInfo parameters for resident multi-mip 2D/Array2D/Cube surfaces"
)]
pub(crate) fn create_2d_mip_array_image_mutable_with_formats(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    sample_count: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    create_2d_mip_array_image_mutable_with_flags(
        ctx,
        width,
        height,
        mip_levels,
        array_layers,
        vk_format,
        compatible_formats,
        sample_count,
        usage,
        vk::ImageCreateFlags::empty(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors VkImageCreateInfo parameters for resident multi-mip 2D/Array2D/Cube surfaces"
)]
pub(crate) fn create_2d_mip_array_image_mutable_with_flags(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    sample_count: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    extra_flags: vk::ImageCreateFlags,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    let layers = array_layers.max(1);
    let mips = mip_levels.max(1);
    if !valid_image_extent(width, height, ctx.policy().caps.max_image_dimension_2d) {
        return Err(E::RecorderStateViolation("create_image_invalid_extent"));
    }
    let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(compatible_formats);
    let mut flags = extra_flags;
    if compatible_formats.len() > 1 {
        flags = flags.bitor(vk::ImageCreateFlags::MUTABLE_FORMAT);
    }
    let mut img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(mips)
        .array_layers(layers)
        .samples(sample_count)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if compatible_formats.len() > 1 {
        img_info = img_info.push_next(&mut format_list);
    }
    image_with_memory(ctx, &img_info)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors VkImageCreateInfo parameters for resident multi-mip 2D/Array2D/Cube surfaces"
)]
pub(crate) fn create_2d_mip_array_image_mutable_with_flags_pooled(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    sample_count: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    extra_flags: vk::ImageCreateFlags,
) -> Res<(vk::Image, VkMemAlloc)> {
    let layers = array_layers.max(1);
    let mips = mip_levels.max(1);
    if !valid_image_extent(width, height, ctx.policy().caps.max_image_dimension_2d) {
        return Err(E::RecorderStateViolation("create_image_invalid_extent"));
    }
    let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(compatible_formats);
    let mut flags = extra_flags;
    if compatible_formats.len() > 1 {
        flags = flags.bitor(vk::ImageCreateFlags::MUTABLE_FORMAT);
    }
    let mut img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(mips)
        .array_layers(layers)
        .samples(sample_count)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if compatible_formats.len() > 1 {
        img_info = img_info.push_next(&mut format_list);
    }
    image_with_pooled_memory(ctx, &img_info)
}

/// Creates a `DEVICE_LOCAL` image of one dimension, on a device that takes `max_width` of it.
pub(crate) fn create_1d_image_mutable_with_formats(
    ctx: &VkHeadlessContext,
    width: u32,
    max_width: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, VkMemAlloc)> {
    if !valid_image_extent(width, 1, max_width) {
        return Err(E::RecorderStateViolation("create_image_invalid_extent"));
    }
    let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(compatible_formats);
    let mut img_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_1D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width,
            height: 1,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if compatible_formats.len() > 1 {
        img_info = img_info
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .push_next(&mut format_list);
    }
    image_with_pooled_memory(ctx, &img_info)
}

fn image_with_pooled_memory(
    ctx: &VkHeadlessContext,
    img_info: &vk::ImageCreateInfo<'_>,
) -> Res<(vk::Image, VkMemAlloc)> {
    let (h, dev) = dev_handles(ctx)?;
    // SAFETY: `dev` is live and extent/format/usage satisfy Vulkan 1.3 image creation rules.
    let image =
        unsafe { dev.create_image(img_info, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
    // SAFETY: `dev` and `image` are live handles.
    let req = unsafe { dev.get_image_memory_requirements(image) };
    let alloc = match alloc_pooled_mem_kind(
        h,
        dev,
        req,
        Mpf::DEVICE_LOCAL,
        Mpf::DEVICE_LOCAL,
        true,
        POOL_KIND_SURFACE,
        false,
    ) {
        Ok(alloc) => alloc,
        Err(e) => {
            // SAFETY: `image` is unbound and unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    // SAFETY: `image` and `alloc.memory` at `alloc.offset` satisfy `req` on `dev`.
    if let Err(e) = unsafe { dev.bind_image_memory(image, alloc.memory, alloc.offset) } {
        free_mem_alloc(h, dev, alloc);
        // SAFETY: Binding failed; `image` is unreferenced.
        unsafe { dev.destroy_image(image, None) };
        return Err(vk_err("vkBindImageMemory", e));
    }
    Ok((image, alloc))
}

fn image_with_memory(
    ctx: &VkHeadlessContext,
    img_info: &vk::ImageCreateInfo<'_>,
) -> Res<(vk::Image, vk::DeviceMemory)> {
    let (h, dev) = dev_handles(ctx)?;
    // SAFETY: `dev` is live and extent/format/usage satisfy Vulkan 1.3 image creation rules.
    let image =
        unsafe { dev.create_image(img_info, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
    // SAFETY: `dev` and `image` are live handles.
    let req = unsafe { dev.get_image_memory_requirements(image) };
    let (memory, _) = match alloc_mem(h, dev, req, vk::MemoryPropertyFlags::DEVICE_LOCAL, true) {
        Ok(pair) => pair,
        Err(e) => {
            // SAFETY: `image` is unbound and unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    // SAFETY: `image` and `memory` were allocated on `dev` with matching requirements.
    if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
        // SAFETY: Binding failed; `memory` is unreferenced.
        unsafe { dev.free_memory(memory, None) };
        // SAFETY: Binding failed; `image` is unreferenced.
        unsafe { dev.destroy_image(image, None) };
        return Err(vk_err("vkBindImageMemory", e));
    }
    Ok((image, memory))
}

/// Creates a 3D `DEVICE_LOCAL` image for resident volumetric storage/sampled textures.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one field of the image"
)]
pub(crate) fn create_3d_image_mutable_with_formats(
    ctx: &VkHeadlessContext,
    width: u32,
    height: u32,
    depth: u32,
    vk_format: vk::Format,
    compatible_formats: &[vk::Format],
    usage: vk::ImageUsageFlags,
    extra_flags: vk::ImageCreateFlags,
) -> Res<(vk::Image, VkMemAlloc)> {
    let d = depth.max(1);
    if width == 0 || height == 0 || d == 0 {
        return Err(E::RecorderStateViolation("create_image_invalid_extent"));
    }
    let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(compatible_formats);
    let flags = if compatible_formats.len() > 1 {
        extra_flags | vk::ImageCreateFlags::MUTABLE_FORMAT
    } else {
        extra_flags
    };
    let mut img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_3D)
        .format(vk_format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: d,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if compatible_formats.len() > 1 {
        img_info = img_info.push_next(&mut format_list);
    }
    image_with_pooled_memory(ctx, &img_info)
}

/// Device RGBA8 color attachment image paired with its memory, `VkImageView`, and tracked state.
pub(crate) struct VkImageEntry {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: PixelFormat,
    pub(crate) layout: vk::ImageLayout,
    pub(crate) initialized: bool,
}

impl VkImageEntry {
    pub(crate) fn create_color(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Res<Self> {
        if format != PixelFormat::Rgba8Unorm {
            return Err(E::UnsupportedPacket("non_rgba8_image_format"));
        }
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT.bitor(vk::ImageUsageFlags::TRANSFER_SRC);
        let (image, memory) =
            create_2d_image_and_mem(ctx, width, height, vk::Format::R8G8B8A8_UNORM, usage)?;
        let (_, dev) = dev_handles(ctx)?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound to valid memory on `dev`.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: `view` creation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        Ok(Self {
            image,
            memory,
            view,
            width,
            height,
            format,
            layout: vk::ImageLayout::UNDEFINED,
            initialized: false,
        })
    }

    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
            unsafe { dev.destroy_image_view(self.view, None) };
            // SAFETY: `self.view` is destroyed and no GPU work references `self.image`.
            unsafe { dev.destroy_image(self.image, None) };
            // SAFETY: `self.image` is destroyed and `self.memory` belongs to `dev`.
            unsafe { dev.free_memory(self.memory, None) };
        }
    }
}

/// Offscreen `TRANSFER_DST | TRANSFER_SRC` image used for intermediate present and linear crop isolation (`I2`).
pub(crate) struct VkTransferImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) vk_format: vk::Format,
    pub(crate) layout: vk::ImageLayout,
}

impl VkTransferImage {
    pub(crate) fn create(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        vk_format: vk::Format,
    ) -> Res<Self> {
        let usage = vk::ImageUsageFlags::TRANSFER_DST.bitor(vk::ImageUsageFlags::TRANSFER_SRC);
        let (image, memory) = create_2d_image_and_mem(ctx, width, height, vk_format, usage)?;
        Ok(Self {
            image,
            memory,
            width,
            height,
            vk_format,
            layout: vk::ImageLayout::UNDEFINED,
        })
    }

    pub(crate) fn matches(&self, width: u32, height: u32, vk_format: vk::Format) -> bool {
        self.width == width && self.height == height && self.vk_format == vk_format
    }

    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            // SAFETY: Caller ensures GPU work referencing `self.image` has completed.
            unsafe { dev.destroy_image(self.image, None) };
            // SAFETY: `self.image` is destroyed and `self.memory` belongs to `dev`.
            unsafe { dev.free_memory(self.memory, None) };
        }
    }
}

pub(crate) fn create_quad_pipeline_layout(ctx: &VkHeadlessContext) -> Res<vk::PipelineLayout> {
    let (_, dev) = dev_handles(ctx)?;
    let info = vk::PipelineLayoutCreateInfo::default();
    // SAFETY: `dev` is a live logical device.
    unsafe { dev.create_pipeline_layout(&info, None) }
        .map_err(|e| vk_err("vkCreatePipelineLayout", e))
}

fn create_shader_module(dev: &ash::Device, words: &[u32]) -> Res<vk::ShaderModule> {
    validate_spirv_words(words)?;
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `dev` is live and `words` is a valid aligned SPIR-V slice.
    unsafe { dev.create_shader_module(&info, None) }.map_err(|e| vk_err("vkCreateShaderModule", e))
}

pub(crate) fn create_quad_pipeline(
    ctx: &VkHeadlessContext,
    layout: vk::PipelineLayout,
) -> Res<vk::Pipeline> {
    let (_, dev) = dev_handles(ctx)?;
    let vert = create_shader_module(dev, QUAD_VERT_SPV)?;
    let frag = match create_shader_module(dev, QUAD_FRAG_SPV) {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: `vert` belongs to `dev` and no pipeline references it.
            unsafe { dev.destroy_shader_module(vert, None) };
            return Err(e);
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let binding = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(QUAD_VERTEX_STRIDE_BYTES)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(8),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(0)
        .scissor_count(0);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [
        vk::DynamicState::VIEWPORT_WITH_COUNT,
        vk::DynamicState::SCISSOR_WITH_COUNT,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
    ];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_fmts = [vk::Format::R8G8B8A8_UNORM];
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);
    let gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: `dev` has `dynamicRendering` enabled, `layout` is a valid `VkPipelineLayout` created
    // on `dev`, and all referenced slices/structs live across `vkCreateGraphicsPipelines`.
    let res = unsafe {
        dev.create_graphics_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&gp), None)
    };
    // SAFETY: Shader modules can be destroyed immediately once pipeline creation returns.
    unsafe { dev.destroy_shader_module(frag, None) };
    // SAFETY: Shader modules can be destroyed immediately once pipeline creation returns.
    unsafe { dev.destroy_shader_module(vert, None) };
    let pipes = res.map_err(|(_, e)| vk_err("vkCreateGraphicsPipelines", e))?;
    pipes.first().copied().ok_or_else(|| {
        vk_err(
            "vkCreateGraphicsPipelines",
            vk::Result::ERROR_INITIALIZATION_FAILED,
        )
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::ops::BitOr;

    use ash::vk;
    use viberden_gpu_core::PixelFormat;

    use super::{
        VkBufferEntry, VkImageEntry, alloc_mem, alloc_mem_preferred, create_quad_pipeline,
        create_quad_pipeline_layout, create_shader_module, find_memory_type,
        is_host_coherent_mapping, valid_image_extent,
    };
    use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap()
    }

    #[test]
    fn what_a_smaller_card_has_no_room_for_goes_to_the_memory_of_the_pc() {
        const MIB: u64 = 1 << 20;
        let mut ctx = val_ctx();
        let all = ctx.handles().unwrap().device_local_bytes();
        // What the driver itself took counts as well, so a limit is not always reached exactly.
        ctx.set_vram_limit(NonZeroU64::new(all));
        assert_eq!(ctx.handles().unwrap().device_local_bytes(), all);
        let used = ctx.handles().unwrap().vram_usage().unwrap().used_bytes;
        ctx.set_vram_limit(NonZeroU64::new(used.saturating_add(64 * MIB)));
        let h = ctx.handles().unwrap();
        assert_eq!(h.device_local_bytes(), used + 64 * MIB);
        assert!(h.vram_usage().unwrap().free_bytes <= 64 * MIB);

        let dev = h.device().unwrap();
        let card = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let take = |size, may_spill| {
            let wanted = vk::MemoryRequirements {
                size,
                alignment: 256,
                memory_type_bits: u32::MAX,
            };
            let taken = alloc_mem_preferred(h, dev, wanted, card, card, may_spill);
            taken.map(|(memory, flags)| {
                // SAFETY: `memory` was just allocated from `dev`, and nothing is bound to it.
                unsafe { dev.free_memory(memory, None) };
                flags.contains(card)
            })
        };
        assert_eq!(take(MIB, false), Ok(true));
        assert_eq!(h.vram_usage().unwrap().refusals, 0);
        assert!(take(256 * MIB, false).is_err());
        assert_eq!(h.vram_usage().unwrap().refusals, 1);
        // A device whose only memory is its own has nowhere else to go.
        let types = h.memory_properties.memory_types_as_slice();
        if types
            .iter()
            .any(|memory| !memory.property_flags.contains(card))
        {
            assert_eq!(take(256 * MIB, true), Ok(false));
        }
    }

    #[test]
    fn pure_memory_host_coherent_and_image_extent_guards() {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            ..Default::default()
        };
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        props.memory_types[1].property_flags =
            vk::MemoryPropertyFlags::DEVICE_LOCAL.bitor(vk::MemoryPropertyFlags::HOST_VISIBLE);
        // Entry at index 2 is beyond `memory_type_count` and must be ignored.
        props.memory_types[2].property_flags = vk::MemoryPropertyFlags::PROTECTED;

        assert_eq!(
            find_memory_type(&props, 0b11, vk::MemoryPropertyFlags::DEVICE_LOCAL, false),
            Ok(1)
        );
        assert_eq!(
            find_memory_type(&props, 0b10, vk::MemoryPropertyFlags::DEVICE_LOCAL, false),
            Ok(1)
        );
        assert_eq!(
            find_memory_type(&props, 0b01, vk::MemoryPropertyFlags::HOST_VISIBLE, false),
            Ok(0)
        );
        // Filter excludes index 1; fallback finds index 0 HOST_VISIBLE.
        assert_eq!(
            find_memory_type(&props, 0b01, vk::MemoryPropertyFlags::DEVICE_LOCAL, true),
            Ok(0)
        );
        assert!(
            find_memory_type(&props, 0b01, vk::MemoryPropertyFlags::DEVICE_LOCAL, false).is_err()
        );
        // Index 2 is outside `memory_type_count`.
        assert!(find_memory_type(&props, 0b100, vk::MemoryPropertyFlags::PROTECTED, true).is_err());

        // Host-coherent mapping truth table ([B1]).
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let hc = vk::MemoryPropertyFlags::HOST_COHERENT;
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let hv_hc = hv.bitor(hc);
        let dl_hv_hc = dl.bitor(hv_hc);
        assert!(is_host_coherent_mapping(hv_hc, hv_hc));
        assert!(is_host_coherent_mapping(hv_hc, dl_hv_hc));
        assert!(!is_host_coherent_mapping(dl, dl_hv_hc));
        assert!(!is_host_coherent_mapping(hv, hv_hc));
        assert!(!is_host_coherent_mapping(hc, hv_hc));
        assert!(!is_host_coherent_mapping(hv_hc, hv));
        assert!(!is_host_coherent_mapping(hv_hc, hc));
        assert!(!is_host_coherent_mapping(hv_hc, dl));

        // Image extent bounds ([D1]).
        assert!(valid_image_extent(1, 1, 64));
        assert!(valid_image_extent(64, 1, 64));
        assert!(valid_image_extent(1, 64, 64));
        assert!(!valid_image_extent(0, 1, 64));
        assert!(!valid_image_extent(1, 0, 64));
        assert!(!valid_image_extent(65, 1, 64));
        assert!(!valid_image_extent(1, 65, 64));
    }

    #[test]
    fn buffer_host_mapping_guards_and_round_trip_pass_validation_on_llvmpipe() {
        let ctx = val_ctx();
        let h = ctx.handles().unwrap();
        let dev = h.device().unwrap();

        // Zero-size memory requirement fails closed ([D2]).
        assert_eq!(
            alloc_mem(
                h,
                dev,
                vk::MemoryRequirements {
                    size: 0,
                    memory_type_bits: u32::MAX,
                    ..Default::default()
                },
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                false,
            ),
            Err(VkBackendError::VulkanApi {
                op: "vkAllocateMemory",
                code: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
            })
        );

        // Buffer: zero size and impossible memory flags rejected without leaking.
        assert_eq!(
            VkBufferEntry::create(
                &ctx,
                0,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                false,
            )
            .err(),
            Some(VkBackendError::RecorderStateViolation(
                "create_buffer_zero_size"
            ))
        );
        assert!(
            VkBufferEntry::create(
                &ctx,
                64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::PROTECTED,
                false,
            )
            .is_err()
        );

        // Host-visible+coherent buffer: empty, partial ([D3]), exact-capacity, and OOB guards.
        let host_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let host_buf = VkBufferEntry::create(
            &ctx,
            16,
            vk::BufferUsageFlags::TRANSFER_SRC.bitor(vk::BufferUsageFlags::TRANSFER_DST),
            host_flags,
            false,
        )
        .unwrap();
        assert_eq!(host_buf.size_bytes, 16);
        assert_eq!(host_buf.write_host(&ctx, &[]), Ok(()));
        assert_eq!(host_buf.read_host(&ctx, 0), Ok(Vec::new()));
        assert!(host_buf.write_host(&ctx, &[1_u8; 17]).is_err());
        assert!(host_buf.read_host(&ctx, 17).is_err());
        let partial = [0xDE, 0xAD, 0xBE, 0xEF];
        host_buf.write_host(&ctx, &partial).unwrap();
        assert_eq!(host_buf.read_host(&ctx, partial.len()).unwrap(), partial);
        let full_payload = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
            0xFF, 0x42,
        ];
        host_buf.write_host(&ctx, &full_payload).unwrap();
        assert_eq!(
            host_buf.read_host(&ctx, full_payload.len()).unwrap(),
            full_payload
        );
        host_buf.destroy(&ctx);

        // Device-local and HOST_VISIBLE-only buffers reject host mapping fail-closed ([B1]).
        let not_hc = VkBackendError::ReadbackError(String::from("buffer_not_host_coherent"));
        let dev_buf = VkBufferEntry::create(
            &ctx,
            64,
            vk::BufferUsageFlags::VERTEX_BUFFER.bitor(vk::BufferUsageFlags::TRANSFER_DST),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )
        .unwrap();
        assert_eq!(dev_buf.size_bytes, 64);
        assert_eq!(dev_buf.write_host(&ctx, &[1]), Err(not_hc.clone()));
        assert_eq!(dev_buf.write_host(&ctx, &[]), Err(not_hc.clone()));
        assert_eq!(dev_buf.read_host(&ctx, 1), Err(not_hc.clone()));
        assert_eq!(dev_buf.read_host(&ctx, 0), Err(not_hc.clone()));
        dev_buf.destroy(&ctx);

        let hv_only = VkBufferEntry::create(
            &ctx,
            32,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            false,
        )
        .unwrap();
        assert_eq!(hv_only.write_host(&ctx, &[1]), Err(not_hc.clone()));
        assert_eq!(hv_only.read_host(&ctx, 1), Err(not_hc));
        hv_only.destroy(&ctx);

        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn image_and_quad_pipeline_lifecycle_passes_validation_on_llvmpipe() {
        let ctx = val_ctx();
        let max_dim = ctx.policy().caps.max_image_dimension_2d;

        // Image: non-RGBA8, zero extent, and above max_image_dimension_2d rejected ([D1]).
        assert_eq!(
            VkImageEntry::create_color(&ctx, 32, 32, PixelFormat::Bgra8Unorm).err(),
            Some(VkBackendError::UnsupportedPacket("non_rgba8_image_format"))
        );
        for (w, h) in [
            (0, 32),
            (32, 0),
            (max_dim.saturating_add(1), 32),
            (32, max_dim.saturating_add(1)),
        ] {
            assert_eq!(
                VkImageEntry::create_color(&ctx, w, h, PixelFormat::Rgba8Unorm).err(),
                Some(VkBackendError::RecorderStateViolation(
                    "create_image_invalid_extent"
                ))
            );
        }
        let img = VkImageEntry::create_color(&ctx, 64, 32, PixelFormat::Rgba8Unorm).unwrap();
        assert_eq!(img.width, 64);
        assert_eq!(img.height, 32);
        assert_eq!(img.format, PixelFormat::Rgba8Unorm);
        assert_eq!(img.layout, vk::ImageLayout::UNDEFINED);
        assert_ne!(img.image, vk::Image::null());
        assert_ne!(img.view, vk::ImageView::null());
        img.destroy(&ctx);

        // Invalid SPIR-V fails closed before vkCreateShaderModule.
        let dev = ctx.handles().unwrap().device().unwrap();
        assert!(matches!(
            create_shader_module(dev, &[0, 0, 0, 0, 0]),
            Err(VkBackendError::ValidationError(_))
        ));

        // Quad pipeline layout and graphics pipeline.
        let layout = create_quad_pipeline_layout(&ctx).unwrap();
        assert_ne!(layout, vk::PipelineLayout::null());
        let pipeline = create_quad_pipeline(&ctx, layout).unwrap();
        assert_ne!(pipeline, vk::Pipeline::null());
        // SAFETY: No command buffer uses `pipeline`; destroys test pipeline before `layout`.
        unsafe { dev.destroy_pipeline(pipeline, None) };
        // SAFETY: `pipeline` is destroyed; destroys test `layout`.
        unsafe { dev.destroy_pipeline_layout(layout, None) };

        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn transfer_image_lifecycle_and_matches_pass_validation_on_llvmpipe() {
        use super::VkTransferImage;

        let ctx = val_ctx();
        assert_eq!(
            VkTransferImage::create(&ctx, 0, 16, vk::Format::R8G8B8A8_UNORM).err(),
            Some(VkBackendError::RecorderStateViolation(
                "create_image_invalid_extent"
            ))
        );
        let rgba = VkTransferImage::create(&ctx, 32, 16, vk::Format::R8G8B8A8_UNORM).unwrap();
        assert!(rgba.matches(32, 16, vk::Format::R8G8B8A8_UNORM));
        assert!(!rgba.matches(64, 16, vk::Format::R8G8B8A8_UNORM));
        assert!(!rgba.matches(32, 32, vk::Format::R8G8B8A8_UNORM));
        assert!(!rgba.matches(32, 16, vk::Format::B8G8R8A8_UNORM));
        assert_eq!(rgba.layout, vk::ImageLayout::UNDEFINED);
        rgba.destroy(&ctx);

        let bgra = VkTransferImage::create(&ctx, 16, 16, vk::Format::B8G8R8A8_UNORM).unwrap();
        assert!(bgra.matches(16, 16, vk::Format::B8G8R8A8_UNORM));
        bgra.destroy(&ctx);

        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn find_memory_type_preferred_selects_cached_or_falls_back() {
        use super::{find_memory_type_preferred, is_host_coherent_mapping, vk_err};

        let hv_hc =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let cached = hv_hc.bitor(vk::MemoryPropertyFlags::HOST_CACHED);

        // Both uncached coherent (index 0) and cached coherent (index 1) present -> prefers index 1.
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 2,
            ..Default::default()
        };
        props.memory_types[0].property_flags = hv_hc;
        props.memory_types[1].property_flags = cached;
        assert_eq!(
            find_memory_type_preferred(&props, 0b11, cached, hv_hc, false),
            Ok(1)
        );
        assert!(is_host_coherent_mapping(hv_hc, cached));

        // Only uncached coherent (index 0) present -> falls back to index 0.
        props.memory_type_count = 1;
        assert_eq!(
            find_memory_type_preferred(&props, 0b11, cached, hv_hc, false),
            Ok(0)
        );
        assert!(is_host_coherent_mapping(hv_hc, hv_hc));

        // Neither coherent type matches -> fails when allow_host_fallback is false.
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        assert_eq!(
            find_memory_type_preferred(&props, 0b11, cached, hv_hc, false),
            Err(vk_err(
                "find_memory_type",
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            ))
        );
    }
}
