//! Images that hold copies of what the GPU drew: one surface, or the levels and layers of a
//! texture that were drawn one by one.

use std::borrow::Cow;
use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::{BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf};

use super::barriers::{cmd_resident_surface_barrier, cmd_resident_surface_barrier_mip};
use super::fused_draw::DrawTransient;
use super::hand_over::{BytesRun, SourceImage};
use super::pending_reads::PendingReads;
use super::requests::GuestLevel;
use super::target_io::decode_f32_le_to_u24_le;
use super::targets::{CachedMipChainImage, CopiedSlices, LevelContent, PooledFeedbackImage};
use super::{ConvertedLevel, Maxwell3dVkSession, MipChainSlice, Res, finished_err};
use crate::VkBackendError as E;
use crate::bindless_heap::BindlessHeap;
use crate::context::VkHeadlessContext;
use crate::resident_surfaces::{
    FxHashMap, ResidentSurfaceKey, ResidentSurfaceTable, bounds_of_all,
    canonical_resident_color_format,
};
use crate::resources::{
    VkBufferEntry, compatible_formats_for, copy_format_for_view,
    create_1d_image_mutable_with_formats, create_2d_mip_array_image_mutable_with_flags_pooled,
    dev_handles,
};
use crate::surface_bytes::Conventions;

/// The views that an image of copies can have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CopyImageKind {
    /// Of one dimension, which no other image can be seen as.
    Line,
    Flat,
    /// Like the flat one, and as cubes.
    Cube,
}

impl CopyImageKind {
    pub(super) const fn flat_or_cube(is_cube: bool) -> Self {
        if is_cube { Self::Cube } else { Self::Flat }
    }
}

/// What decoded texels have to become to go beside the levels that surfaces hold. Done when they are
/// copied: most draws find them in the image already.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TexelsBeside {
    AsTheyAre,
    FloatsToUnorm24,
    Unorm16ToFloats,
}

impl TexelsBeside {
    /// For texels of `format` in an image that holds levels of `base` surfaces. `None` when they
    /// cannot share one.
    pub(crate) const fn new(base: vk::Format, format: vk::Format) -> Option<Self> {
        use vk::Format as F;
        Some(match (format, base) {
            (F::D32_SFLOAT, F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::R32_SFLOAT)
            | (F::D16_UNORM, F::D16_UNORM) => Self::AsTheyAre,
            (F::D32_SFLOAT, F::D24_UNORM_S8_UINT) => Self::FloatsToUnorm24,
            (F::D16_UNORM, F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT) => Self::Unorm16ToFloats,
            (F::D32_SFLOAT | F::D16_UNORM, _) => return None,
            _ => Self::AsTheyAre,
        })
    }

    fn convert(self, texels: &[u8]) -> Cow<'_, [u8]> {
        match self {
            Self::AsTheyAre => Cow::Borrowed(texels),
            Self::FloatsToUnorm24 => {
                let mut words = texels.to_vec();
                decode_f32_le_to_u24_le(&mut words);
                Cow::Owned(words)
            }
            Self::Unorm16ToFloats => {
                let depths = texels.as_chunks::<2>().0;
                let mut floats = Vec::with_capacity(texels.len().saturating_mul(2));
                for &depth in depths {
                    let depth = f32::from(u16::from_le_bytes(depth)) / 65_535.0;
                    floats.extend_from_slice(&depth.to_le_bytes());
                }
                Cow::Owned(floats)
            }
        }
    }
}

/// What tells one image of copies from another in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CopyImageShape {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) kind: CopyImageKind,
    pub(super) format: vk::Format,
    pub(super) sample_count: vk::SampleCountFlags,
}

/// A texture to be put together.
pub(super) struct MipChainRequest<'a> {
    pub(super) slices: &'a Arc<[MipChainSlice]>,
    pub(super) guest_levels: &'a [GuestLevel],
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) cube_compatible: bool,
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
}

/// One level of one layer to be written before the image is sampled.
pub(super) struct MipChainCopy {
    source: MipChainCopySource,
    image: vk::Image,
    /// Everything that the image holds, which changes layout together.
    aspect: vk::ImageAspectFlags,
    /// What the source holds of it.
    copied: vk::ImageAspectFlags,
    format: vk::Format,
    layer: u32,
    mip: u32,
    width: u32,
    height: u32,
    old_layout: Lay,
}

enum MipChainCopySource {
    Surface(ResidentSurfaceKey),
    /// With the buffer that has the bytes of guest memory, if there are any.
    Converted(Arc<ConvertedLevel>, BytesRun, Option<vk::Buffer>),
    Buffer(vk::Buffer, u64),
}

/// Whether a slot of the heap reads the copy, which has to stay as it is until another takes its
/// place there.
pub(super) fn is_in_heap(heap: Option<&BindlessHeap>, copy: &PooledFeedbackImage) -> bool {
    heap.is_some_and(|heap| {
        copy.views
            .values()
            .any(|&view| heap.any_slot_contains_view(view))
    })
}

impl MipChainCopySource {
    fn surfaces(&self) -> impl Iterator<Item = &ResidentSurfaceKey> {
        let (one, parts) = match self {
            Self::Surface(key) => (Some(key), &[][..]),
            Self::Converted(level, ..) => (None, level.plan.sources.as_slice()),
            Self::Buffer(_, _) => (None, &[][..]),
        };
        one.into_iter().chain(parts.iter().map(|part| &part.key))
    }
}

impl MipChainCopy {
    pub(super) fn surfaces(&self) -> impl Iterator<Item = &ResidentSurfaceKey> {
        self.source.surfaces()
    }

    #[inline]
    pub(super) fn has_converted(copies: &[Self]) -> bool {
        copies
            .iter()
            .any(|c| matches!(c.source, MipChainCopySource::Converted(..)))
    }
}

impl Maxwell3dVkSession {
    pub(super) fn note_kept_copies(&self) {
        let sizes = [self.feedback_copy_cache.size(), self.mip_chain_cache.size()];
        let sum = |all: [usize; 2]| all.map(|n| n as u64).iter().sum();
        let perf = &self.perf;
        (perf.wk_copies_kept).store(sum(sizes.map(|(count, _)| count)), Ordering::Relaxed);
        (perf.wk_copy_bytes_kept).store(sum(sizes.map(|(_, bytes)| bytes)), Ordering::Relaxed);
    }

    pub(super) fn count_surface_image(&self) {
        self.perf
            .wk_surface_images_made
            .fetch_add(1, Ordering::Relaxed);
    }

    /// An image of copies of `shape`, one that is no longer used if there is any.
    pub(super) fn take_copy_image(&mut self, shape: CopyImageShape) -> Res<PooledFeedbackImage> {
        if let Some(kept) = self.feedback_image_pool.take(&shape) {
            return Ok(kept);
        }
        self.perf
            .wk_copy_images_made
            .fetch_add(1, Ordering::Relaxed);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let usage = vk::ImageUsageFlags::TRANSFER_DST
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::SAMPLED);
        let formats = compatible_formats_for(shape.format);
        let flags = match shape.kind {
            CopyImageKind::Cube => vk::ImageCreateFlags::CUBE_COMPATIBLE,
            _ => vk::ImageCreateFlags::empty(),
        };
        let (image, memory) = if shape.kind == CopyImageKind::Line {
            let max_width = self.device_limits.max_image_dimension_1d;
            create_1d_image_mutable_with_formats(
                ctx,
                shape.width,
                max_width,
                shape.format,
                formats,
                usage,
            )?
        } else {
            create_2d_mip_array_image_mutable_with_flags_pooled(
                ctx,
                shape.width,
                shape.height,
                shape.mip_levels,
                shape.array_layers,
                shape.format,
                formats,
                shape.sample_count,
                usage,
                flags,
            )?
        };
        let size = memory.size;
        Ok(PooledFeedbackImage {
            shape,
            bytes: usize::try_from(size).unwrap_or(usize::MAX),
            image,
            memory,
            views: FxHashMap::default(),
        })
    }

    /// The view of the image that holds the levels of `req`. `copies` gets those that changed
    /// since the image last held them.
    #[expect(
        clippy::too_many_lines,
        reason = "finds or makes the image, then lists the copies of drawn levels and of guest levels"
    )]
    pub(super) fn prepare_mip_chain_assemble(
        &mut self,
        req: &MipChainRequest<'_>,
        transient: &mut DrawTransient,
        copies: &mut Vec<MipChainCopy>,
    ) -> Res<(vk::Image, vk::ImageView)> {
        self.device_limits.check_view(req.view_type)?;
        let want_view_key = (req.vk_format, req.aspect, req.swizzle, req.view_type);
        // O(1) L1 hit: avoids 270-slice scans, surface lookups, and cache hashing when the same
        // `Arc<[MipChainSlice]>` is sampled repeatedly across draws with no overlapping writes and
        // no new `deferred_rests` inserted since this slice list was last verified.
        if req.guest_levels.is_empty() {
            let written = self.resident_surfaces.written();
            let cur_deferred_gen = self.deferred_rests_gen;
            let mut hit_idx = None;
            let mut hit_pair = None;
            for (i, slot) in self.mip_chain_l1.iter_mut().enumerate() {
                let Some(hit) = slot.as_mut() else {
                    continue;
                };
                if hit.deferred_gen == cur_deferred_gen
                    && Arc::ptr_eq(&hit.slices, req.slices)
                    && hit.mip_levels == req.mip_levels
                    && hit.array_layers == req.array_layers
                    && hit.cube_compatible == req.cube_compatible
                    && hit.view_key == want_view_key
                    && !written.any_since(hit.seen, hit.bounds)
                {
                    hit.seen = written.now();
                    hit_idx = Some(i);
                    hit_pair = Some((hit.image, hit.view));
                    break;
                }
            }
            if let Some(pair) = hit_pair {
                if let Some(i) = hit_idx
                    && i > 0
                {
                    self.mip_chain_l1.swap(0, i);
                }
                return Ok(pair);
            }
        }
        if !self.deferred_rests.is_empty() {
            for slice in req.slices.iter() {
                if let Some(conv) = &slice.converted {
                    for &src_id in &conv.source_image_ids {
                        if self.deferred_rests.contains_key(&src_id) {
                            self.materialize_deferred_leftover_by_id(src_id)?;
                        }
                    }
                } else if let Some(id) = slice.image_id {
                    if self.deferred_rests.contains_key(&id) {
                        self.materialize_deferred_leftover_by_id(id)?;
                    }
                } else if let Some(id) = self
                    .resident_surfaces
                    .find_with_id(&slice.surface, slice.handle, slice.image_id)
                    .and_then(|h| self.resident_surfaces.get_by_handle(h))
                    .filter(|e| e.deferred_leftover)
                    .map(|e| e.image_id)
                {
                    self.materialize_deferred_leftover_by_id(id)?;
                }
            }
        }
        let first = req.slices.first().ok_or_else(finished_err)?;
        let (width, height) = req
            .slices
            .iter()
            .map(|s| (s.layer, s.mip, s.width, s.height))
            .chain(
                req.guest_levels
                    .iter()
                    .map(|l| (l.layer, l.mip, l.width, l.height)),
            )
            .find_map(|(layer, mip, w, h)| (layer == 0 && mip == 0).then_some((w, h)))
            .ok_or_else(finished_err)?;
        let mip_levels = req.mip_levels.max(1);
        let array_layers = req.array_layers.max(1);
        let kind = match req.view_type {
            vk::ImageViewType::TYPE_1D => CopyImageKind::Line,
            _ => CopyImageKind::flat_or_cube(req.cube_compatible),
        };
        let first_phys = (first.surface.phys_ranges.first().copied()).unwrap_or((0, 0));
        let (format, aspect_all, bytes_key) = {
            if let Some(level) = &first.converted {
                let key = &level.plan.target.key;
                (
                    canonical_resident_color_format(req.vk_format),
                    req.aspect,
                    Some((
                        Arc::clone(&key.phys_ranges),
                        key.layout,
                        key.zeta_guest_format,
                    )),
                )
            } else {
                let entry = self
                    .resident_surfaces
                    .find_with_id(&first.surface, first.handle, first.image_id)
                    .and_then(|handle| self.resident_surfaces.get_by_handle(handle))
                    .ok_or_else(finished_err)?;
                (
                    copy_format_for_view(entry.base_format, req.vk_format),
                    entry.aspects(),
                    None,
                )
            }
        };
        let cache_key = (
            first_phys,
            width,
            height,
            mip_levels,
            array_layers,
            kind,
            format,
            bytes_key,
        );
        // Single-lookup steady-state fast path when the mip-chain image is already cached and
        // unchanged since its last draw (avoids 3x `mip_chain_cache` hash lookups per draw).
        if let Some(cached) = self.mip_chain_cache.use_of(&cache_key) {
            let written = self.resident_surfaces.written();
            if cached.has_last_of(req.slices, written)
                && req
                    .guest_levels
                    .iter()
                    .all(|l| cached.holds(l.layer, l.mip, &LevelContent::Guest(l.content_id)))
            {
                let bounds_opt = cached.copied.as_mut().map(|last| {
                    last.seen = written.now();
                    (last.bounds, last.seen)
                });
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = cached.fb.get_or_create_view(dev, want_view_key)?;
                let image = cached.fb.image;
                if req.guest_levels.is_empty()
                    && let Some((bounds, seen)) = bounds_opt
                {
                    let new_hit = super::MipChainL1Hit {
                        slices: Arc::clone(req.slices),
                        bounds,
                        seen,
                        deferred_gen: self.deferred_rests_gen,
                        mip_levels: req.mip_levels,
                        array_layers: req.array_layers,
                        cube_compatible: req.cube_compatible,
                        view_key: want_view_key,
                        image,
                        view,
                    };
                    if let Some(existing) = self.mip_chain_l1.iter_mut().find(|entry| {
                        entry.as_ref().is_some_and(|h| {
                            Arc::ptr_eq(&h.slices, req.slices)
                                && h.mip_levels == req.mip_levels
                                && h.array_layers == req.array_layers
                                && h.cube_compatible == req.cube_compatible
                                && h.view_key == want_view_key
                        })
                    }) {
                        *existing = Some(new_hit);
                    } else {
                        let slot = self.mip_chain_l1_next & (super::MIP_CHAIN_L1_SLOTS - 1);
                        self.mip_chain_l1_next = self.mip_chain_l1_next.wrapping_add(1);
                        self.mip_chain_l1[slot] = Some(new_hit);
                    }
                }
                return Ok((image, view));
            }
        } else {
            self.perf.wk_mc_misses.fetch_add(1, Ordering::Relaxed);
            let fb = self.take_copy_image(CopyImageShape {
                width,
                height,
                mip_levels,
                array_layers,
                kind,
                format,
                sample_count: vk::SampleCountFlags::TYPE_1,
            })?;
            let chain = CachedMipChainImage {
                fb,
                levels: FxHashMap::default(),
                copied: None,
            };
            let heap = self.bindless_heap.as_ref();
            let in_heap = |kept: &CachedMipChainImage| is_in_heap(heap, &kept.fb);
            let evicted = (self.mip_chain_cache).insert(cache_key.clone(), chain, in_heap);
            if !evicted.is_empty() {
                for slot in &mut self.mip_chain_l1 {
                    *slot = None;
                }
                for old in &evicted {
                    let old_img = old.fb.image;
                    self.bound_textures.retain(|_, b| b.image != old_img);
                }
            }
            (self.perf.wk_mc_evicts).fetch_add(evicted.len() as u64, Ordering::Relaxed);
            (transient.pooled_feedback_images).extend(evicted.into_iter().map(|old| old.fb));
            self.note_kept_copies();
        }
        let written = self.resident_surfaces.written();
        let has_all = (self.mip_chain_cache.use_of(&cache_key))
            .is_some_and(|cached| cached.has_last_of(req.slices, written));
        // Hundreds of slices, and most draws find none of them changed.
        let slices: &[MipChainSlice] = if has_all { &[] } else { req.slices };
        let bytes_run = slices
            .iter()
            .filter_map(|slice| slice.converted.as_ref())
            .map(|level| level.plan.buffer_bytes)
            .max()
            .map(|bytes| self.bytes_run(bytes, transient))
            .transpose()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let cached = (self.mip_chain_cache)
            .use_of(&cache_key)
            .ok_or_else(finished_err)?;
        let view = cached
            .fb
            .get_or_create_view(dev, (req.vk_format, req.aspect, req.swizzle, req.view_type))?;
        let image = cached.fb.image;
        let surfaces = &self.resident_surfaces;
        let version_of = |key: &ResidentSurfaceKey, handle, image_id| {
            let entry = (surfaces.find_with_id(key, handle, image_id))
                .and_then(|at| surfaces.get_by_handle(at));
            let entry = entry.ok_or_else(finished_err)?;
            Ok((entry.image_id, entry.content.producer_gen()))
        };
        for slice in slices {
            let content = if let Some(level) = &slice.converted {
                let key = &level.plan.target.key;
                LevelContent::Converted {
                    sources: level
                        .source_image_ids
                        .iter()
                        .map(|&id| {
                            let entry = surfaces.find_by_image_id(id).ok_or_else(finished_err)?;
                            Ok((entry.image_id, entry.content.producer_gen()))
                        })
                        .collect::<Res<_>>()?,
                    from_memory: Arc::clone(&level.from_memory),
                    phys_ranges: Arc::clone(&key.phys_ranges),
                    layout: key.layout,
                    zeta_guest_format: key.zeta_guest_format,
                }
            } else {
                let (image_id, producer_gen) =
                    version_of(&slice.surface, slice.handle, slice.image_id)?;
                LevelContent::Surface {
                    image_id,
                    producer_gen,
                }
            };
            if !cached.holds(slice.layer, slice.mip, &content) {
                self.perf.wk_fb_copies.fetch_add(1, Ordering::Relaxed);
                self.perf.wk_mc_copies.fetch_add(1, Ordering::Relaxed);
                let source = match (&slice.converted, bytes_run) {
                    (Some(level), Some(run)) => {
                        let upload = match &*level.from_memory {
                            [] => None,
                            bytes => Some(upload_buffer(ctx, bytes, transient)?),
                        };
                        MipChainCopySource::Converted(Arc::clone(level), run, upload)
                    }
                    _ => MipChainCopySource::Surface(slice.surface.clone()),
                };
                copies.push(MipChainCopy {
                    source,
                    image,
                    aspect: aspect_all,
                    copied: aspect_all,
                    format,
                    layer: slice.layer,
                    mip: slice.mip,
                    width: slice.width,
                    height: slice.height,
                    old_layout: cached.replace_level(slice.layer, slice.mip, content),
                });
            }
        }
        let written = self.resident_surfaces.written();
        match &mut cached.copied {
            Some(last) if has_all => last.seen = written.now(),
            last => {
                *last = Some(CopiedSlices {
                    slices: Arc::clone(req.slices),
                    bounds: bounds_of_all(slices.iter().flat_map(MipChainSlice::surfaces)),
                    seen: written.now(),
                });
            }
        }
        for level in req.guest_levels {
            let content = LevelContent::Guest(level.content_id);
            if !cached.holds(level.layer, level.mip, &content) {
                let pixels = level.beside.convert(&level.pixels);
                let (buffer, offset) =
                    upload_buffer_staged(ctx, &mut self.upload_arena, &pixels, transient)?;
                self.perf.wk_mc_copies.fetch_add(1, Ordering::Relaxed);
                copies.push(MipChainCopy {
                    source: MipChainCopySource::Buffer(buffer, offset),
                    image,
                    aspect: aspect_all,
                    copied: req.aspect,
                    format,
                    layer: level.layer,
                    mip: level.mip,
                    width: level.width,
                    height: level.height,
                    old_layout: cached.replace_level(level.layer, level.mip, content),
                });
            }
        }
        Ok((image, view))
    }
}

/// Stages `bytes` in `upload_arena` (zero `vkCreateBuffer`/`vkAllocateMemory` overhead),
/// falling back to a transient `VkBufferEntry` only when the arena cannot fit the upload.
fn upload_buffer_staged(
    ctx: &VkHeadlessContext,
    arena: &mut crate::upload_arena::UploadArena,
    bytes: &[u8],
    transient: &mut DrawTransient,
) -> Res<(vk::Buffer, u64)> {
    if !bytes.is_empty()
        && let Some((buf, off)) = arena.stage(ctx, bytes, 16)
    {
        return Ok((buf, off));
    }
    let buf = upload_buffer(ctx, bytes, transient)?;
    Ok((buf, 0))
}

/// A buffer with `bytes` to copy from, which goes with `transient`.
fn upload_buffer(
    ctx: &VkHeadlessContext,
    bytes: &[u8],
    transient: &mut DrawTransient,
) -> Res<vk::Buffer> {
    let len = u64::try_from(bytes.len())
        .map_err(|_| E::RecorderStateViolation("mip_chain_level_size_overflow"))?;
    let entry = VkBufferEntry::create(
        ctx,
        len.max(4),
        BufUse::TRANSFER_SRC,
        Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT),
        false,
    )?;
    let buffer = entry.buffer;
    let written = entry.write_host(ctx, bytes);
    transient.owned_buffers.push(entry);
    written.map(|()| buffer)
}

/// Records `copies`, outside of a render pass. `reads` learns when a source stayed in the general
/// layout, which later writes to it have to wait for.
pub(super) fn record_mip_chain_copies(
    surfaces: &mut ResidentSurfaceTable,
    reads: &mut PendingReads,
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    copies: &[MipChainCopy],
) -> Res<()> {
    if copies.is_empty() {
        return Ok(());
    }
    let mut stack_sources = [SourceImage {
        image: vk::Image::null(),
        layout: Lay::UNDEFINED,
        format: vk::Format::UNDEFINED,
    }; 8];
    let mut heap_sources: Vec<SourceImage> = Vec::new();
    for copy in copies {
        let mut stack_len = 0_usize;
        heap_sources.clear();
        let mut push_source = |src: SourceImage| {
            if !heap_sources.is_empty() {
                heap_sources.push(src);
            } else if let Some(slot) = stack_sources.get_mut(stack_len) {
                *slot = src;
                stack_len = stack_len.saturating_add(1);
            } else {
                heap_sources.reserve(stack_sources.len().saturating_add(4));
                heap_sources.extend_from_slice(&stack_sources);
                heap_sources.push(src);
            }
        };
        let mut prepare_source = |entry: &mut crate::resident_surfaces::ResidentSurfaceEntry| {
            if entry.current_layout == Lay::GENERAL {
                // Copies read from the general layout, and earlier writes were already waited
                // for. A change of layout here would stall the next write to the surface.
                reads.copied_surface = true;
            } else {
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    entry.aspects(),
                    entry.current_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
            }
            push_source(SourceImage {
                image: entry.image,
                layout: entry.current_layout,
                format: entry.base_format,
            });
        };
        match &copy.source {
            MipChainCopySource::Surface(key) => {
                let entry = surfaces.get_mut(key).ok_or_else(finished_err)?;
                prepare_source(entry);
            }
            MipChainCopySource::Converted(level, ..) => {
                for &image_id in &level.source_image_ids {
                    let entry = surfaces
                        .find_by_image_id_mut(image_id)
                        .ok_or_else(finished_err)?;
                    prepare_source(entry);
                }
            }
            MipChainCopySource::Buffer(_, _) => {}
        }
        let sources: &[SourceImage] = if !heap_sources.is_empty() {
            &heap_sources
        } else {
            stack_sources.get(..stack_len).unwrap_or(&[])
        };
        let barrier = |old_layout, new_layout| {
            cmd_resident_surface_barrier_mip(
                dev,
                cb,
                copy.image,
                copy.aspect,
                copy.mip,
                copy.layer,
                old_layout,
                new_layout,
            );
        };
        barrier(copy.old_layout, Lay::TRANSFER_DST_OPTIMAL);
        let target = vk::ImageSubresourceLayers {
            aspect_mask: copy.copied,
            mip_level: copy.mip,
            base_array_layer: copy.layer,
            layer_count: 1,
        };
        let extent = vk::Extent3D {
            width: copy.width,
            height: copy.height,
            depth: 1,
        };
        match &copy.source {
            MipChainCopySource::Converted(level, run, upload) => {
                run.record(
                    dev,
                    cb,
                    &level.plan,
                    *upload,
                    &sources,
                    Conventions {
                        turing_gob_swap: level.turing_gob_swap,
                        host_depth_is_24_bits: copy.format == vk::Format::D24_UNORM_S8_UINT,
                    },
                )?;
                let regions = level.copies(copy.aspect, (copy.mip, copy.layer))?;
                // SAFETY: the pass left the texels of the level in its buffer, and the level of
                // `copy.image` is in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        run.buffer,
                        copy.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &regions,
                    );
                }
            }
            MipChainCopySource::Surface(_) => {
                let &SourceImage { image, layout, .. } =
                    sources.first().ok_or_else(finished_err)?;
                let region = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: copy.copied,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(target)
                    .extent(extent)];
                // SAFETY: `image` is in `layout`, the level of `copy.image` is in
                // `TRANSFER_DST_OPTIMAL`, their texels have the same size and `extent` fits both.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        image,
                        layout,
                        copy.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
            }
            &MipChainCopySource::Buffer(buffer, offset) => {
                let region = [vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(target)
                    .image_extent(extent)];
                // SAFETY: `buffer` holds the texels of the level, tightly packed, and the level of
                // `copy.image` is in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        buffer,
                        copy.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
            }
        }
        barrier(Lay::TRANSFER_DST_OPTIMAL, Lay::SHADER_READ_ONLY_OPTIMAL);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_depths_become_what_the_drawn_levels_hold() {
        let copied = |base, format, texels: &[u8]| {
            TexelsBeside::new(base, format).map(|beside| beside.convert(texels).into_owned())
        };
        let (half, all) = (0.5f32.to_le_bytes(), 1.0f32.to_le_bytes());
        let floats = [half, all].concat();

        // An image of 24 bits takes them as whole numbers.
        let unorm = copied(
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT,
            &floats,
        );
        let words: Vec<u32> = unorm
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| u32::from_le_bytes(word))
            .collect();
        assert_eq!(words, [0x80_0000, 0xFF_FFFF]);

        // One of floats takes 16 bits as floats, and floats as they are.
        let (z16, float) = (vk::Format::D16_UNORM, vk::Format::D32_SFLOAT_S8_UINT);
        let widened = copied(float, z16, &[0, 0, 0xFF, 0xFF]).unwrap();
        assert_eq!(widened, [0.0f32.to_le_bytes(), all].concat());
        let kept = copied(float, vk::Format::D32_SFLOAT, &floats).unwrap();
        assert_eq!(kept, floats);

        // Depths never go beside colours of another kind, and colours are not touched.
        let colour = vk::Format::R8G8B8A8_UNORM;
        assert!(copied(colour, vk::Format::D32_SFLOAT, &floats).is_none());
        assert_eq!(copied(colour, colour, &floats).unwrap(), floats);
    }
}
