//! Textures bound to a draw, from the cache, resident surfaces or guest memory.

use super::texel_windows::WrittenBuffers;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool,
    Maxwell3dDrawSnapshot, NativeRootTables,
};
use viberden_hw_spec::maxwell::{
    MsaaMode, TextureHandle, TextureType, TicDescriptor, TscDescriptor,
};
use viberden_shader::{ShaderStage, TexTarget, Texture2dBinding, texture_2d_descriptor_binding};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::bindless_heap::{CachedHeapCandidateSlot, CachedHeapMipChainCandidate, CoveredTexture};
use super::cbufs::{
    CbufReadCache, InlinePageEpochTable, read_cbuf_word, read_native_root_table_word,
    stage_const_buffers,
};
use super::descriptor_cache::{
    CachedResidentTexFast, CachedResidentTexFastSource, CachedStaticTexFast, CachedTicSlot,
    DescPoolEpochs, DescriptorPoolCache, tic_raw_address_is_unmapped,
};
use super::handles::VkMaxwell3dLandHandle;
use super::ranges::PhysRangeCache;
use super::resident_textures::{try_bind_partly_drawn_texture, try_resolve_resident_tex_binding};
use super::spare_buffers::Texels;
use super::state::first_stage;
use super::surface_mirror::Surfaces;
use super::texture_cache::{DrawScratchBuffers, RegionEpochs, TextureDecodeCache, WritesSeen};
use super::tic::{
    DecodedTexture2d, build_sampler_from_tsc, compute_tic_cache_footprint,
    decode_tic_metadata_only, decode_tic_metadata_with_format, format_tic_diagnostic,
    format_tic_unmapped_diagnostic, make_null_decoded_texture_2d, read_descriptor_words,
    read_tic_texture_data_with_gob_swap, retarget_decoded_texture,
};

use super::worker::{CbufData, OptionalDrawStages};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX};
use crate::maxwell_3d::{ResidentTexBinding, ResidentTexSource};

use crate::maxwell_3d_state::{MAX_TEXTURE_2D_SLOTS, Maxwell3dSamplerConfig, SampleGrid};
use crate::resident_surfaces::ranges_overlap;

/// Fetches and decodes all referenced 2D textures for `stage` from guest TIC/TSC descriptor pools
/// and GPU memory.
#[expect(
    clippy::too_many_arguments,
    reason = "resolves guest bindless TIC/TSC descriptors with selector mode from GPU RAM"
)]
pub fn fetch_maxwell_textures_2d(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_with_cache(
        stage,
        bindings,
        stage_cbufs,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        bus,
        None,
        None,
        None,
    )
}

pub(super) struct ResidentTexLookupCtx<'a> {
    pub(super) written: Option<WrittenBuffers<'a>>,
    pub(super) surfaces: Surfaces<'a, 'a>,
    pub(super) topology_epoch: u64,
    pub(super) land_epoch: u64,
    pub(super) active_write_ranges: &'a [(u64, u64)],
    pub(super) land_handle: &'a VkMaxwell3dLandHandle,
    pub(super) phys_range_cache: &'a mut PhysRangeCache,
    pub(super) out_bindings: Vec<ResidentTexBinding>,
    pub(super) out_normalized: Vec<bool>,
    pub(super) out_guest_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    pub(super) as_tex_hits: &'a AtomicU64,
    pub(super) feedback_copies: &'a AtomicU64,
    pub(super) skipped_stale_resident: bool,
    pub(super) any_clean_resident_hit: bool,
    /// Reads what a surface holds under another layout or format without guest memory
    /// (`image_alias=gpu`): whether the console swaps the halves of GOBs like Turing does.
    pub(super) converts_with_gob_swap: Option<bool>,
    /// Such a texture may also have bytes that only guest memory has. Nobody watches them, so it has
    /// to be looked up again each time.
    pub(super) completes_from_memory: bool,
    /// Why no surface stands for the last texture that was looked up, for the log.
    pub(super) through_memory: &'static str,
    pub(super) out_heap_candidates: Vec<CachedHeapCandidateSlot>,
    pub(super) out_heap_mip_candidates: Vec<CachedHeapMipChainCandidate>,
    /// Places of the heap that stay empty while a surface is drawn over their memory.
    pub(super) out_covered: Vec<(u32, CoveredTexture)>,
    /// Observed `(first_phys, orig_w, orig_h, logical_w, logical_h)` GOB-identical corner samples
    /// for learned logical RT extent shrinking.
    pub(super) out_learned_extents: Vec<(u64, u32, u32, u32, u32)>,
    /// `(first_phys, sample_w, sample_h)` sampled larger than an existing shrunk resident surface
    /// sharing the same BlockLinear grid (per-shape blacklist).
    pub(super) out_unsafe_extents: Vec<(u64, u32, u32)>,
    pub(super) perf: Option<&'a crate::maxwell_3d::Vk3dPerfAtomics>,
}

impl ResidentTexLookupCtx<'_> {
    /// Whether place `slot` of the heap stays empty for now: `ranges`, the memory of `tic`, holds a
    /// part of a drawn surface or of several. Most such descriptors are left from another use of the
    /// memory, and to land live targets for them is work for nothing.
    pub(super) fn is_covered(
        &mut self,
        slot: u32,
        tic: &TicDescriptor,
        ranges: &[(u64, u64)],
    ) -> bool {
        let covered = (self.surfaces.drawn_on(ranges))
            .any(|surface| surface.is_partial() || surface.key.phys_ranges.as_ref() != ranges);
        if covered {
            let texture = CoveredTexture {
                address: tic.address,
                len: compute_tic_cache_footprint(tic).unwrap_or(1),
                ranges: ranges.into(),
            };
            self.out_covered.push((slot, texture));
        }
        covered
    }

    /// `false`: no surface stands for the texture, because of `why`.
    pub(super) const fn goes_through_memory(&mut self, why: &'static str) -> bool {
        self.through_memory = why;
        false
    }

    #[inline]
    pub(super) fn push_binding(&mut self, binding: ResidentTexBinding, normalized: bool) {
        self.out_bindings.push(binding);
        self.out_normalized.push(normalized);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves guest bindless TIC/TSC descriptors with optional content-validated LRU cache"
)]
pub(super) fn fetch_maxwell_textures_2d_with_cache(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_inner(
        stage,
        bindings,
        stage_cbufs,
        None,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        false,
        bus,
        cache,
        null_tex_counter,
        scratch,
        None,
    )
}

/// Returns `Some(tic_phys_ranges)` if `tic`'s guest physical footprint overlaps any
/// `dirty_on_gpu` resident surface (`[B1]`), so fallback decode lands dirty surfaces and bypasses
/// `TextureDecodeCache`'s epoch fast-path.
pub(super) fn tic_dirty_overlap_phys_ranges(
    tic: &TicDescriptor,
    pre_resolved_phys: Option<&[(u64, u64)]>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    bus: &dyn GpuMemoryBus,
) -> Option<Vec<(u64, u64)>> {
    let res_ctx = resident_ctx?;
    if res_ctx.land_handle.dirty_surface_count() == 0 {
        return None;
    }
    if let Some(tic_phys) = pre_resolved_phys {
        return res_ctx
            .land_handle
            .overlaps_dirty_phys_ranges(tic_phys)
            .then(|| tic_phys.to_vec());
    }
    let footprint = compute_tic_cache_footprint(tic)?;
    let Ok(tic_phys) = res_ctx
        .phys_range_cache
        .resolve_texture(tic, ByteLen::new(footprint), bus)
    else {
        return Some(Vec::new());
    };
    res_ctx
        .land_handle
        .overlaps_dirty_phys_ranges(&tic_phys)
        .then(|| tic_phys.to_vec())
}

#[expect(
    clippy::too_many_arguments,
    reason = "reads stage texture handles from NativeRootTables or already-fetched cbuf slices"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one arm per way a texture handle can reach the shader"
)]
pub(super) fn read_stage_tex_handles(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    already_fetched_cbufs: &[(ShaderStage, u32, CbufData)],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    cbuf_cache: Option<&mut CbufReadCache>,
    bus: &mut dyn GpuMemoryBus,
    out_handles: &mut Vec<(u32, u32)>,
) -> Result<(), GpuExecError> {
    out_handles.clear();
    out_handles.reserve(bindings.len());
    // Fast path: 99%+ of texture handles live in a root table or an already-fetched constant
    // buffer, avoiding the 256-byte stack scratch, `min_off`/`max_end` pre-scan, and cache probes.
    let mut cached_borrowed: Option<(u32, u32, &[u8])> = None;
    for (idx, tex) in bindings.iter().enumerate() {
        let cb_slot = tex.cbuf_binding.unwrap_or(tex_cb_index);
        if NativeRootTables::is_bank(cb_slot) {
            let handle = viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_tex_handle_oob",
                )
            })?;
            out_handles.push(TextureHandle::decode_pair(handle, via_header_index));
            continue;
        }
        let borrowed_entry = match cached_borrowed {
            Some(entry) if entry.0 == cb_slot => Some((entry.1, entry.2)),
            _ => {
                let cb_idx = usize::try_from(cb_slot)
                    .ok()
                    .filter(|&i| i < stage_cbufs.len())
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_tex_cb_out_of_range",
                    ))?;
                let tex_cb = stage_cbufs
                    .get(cb_idx)
                    .and_then(|c| *c)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))?;
                if let Some((_, _, data)) = already_fetched_cbufs
                    .iter()
                    .find(|(st, s, _)| *st == stage && *s == cb_slot)
                {
                    let sl = data.as_slice();
                    cached_borrowed = Some((cb_slot, tex_cb.size, sl));
                    Some((tex_cb.size, sl))
                } else {
                    None
                }
            }
        };
        if let Some((cb_size, sl)) = borrowed_entry {
            let mut in_borrowed = true;
            let handle_res = viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                let end_u64 = u64::from(offset)
                    .checked_add(4)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_tex_handle_oob"))?;
                if end_u64 <= u64::from(cb_size)
                    && let (Ok(start), Ok(end)) =
                        (usize::try_from(offset), usize::try_from(end_u64))
                    && let Some(chunk) = sl.get(start..end)
                {
                    let mut raw = [0u8; 4];
                    raw.copy_from_slice(chunk);
                    Ok(u32::from_le_bytes(raw))
                } else {
                    in_borrowed = false;
                    Err(GpuExecError::InvalidSurface("maxwell3d_tex_handle_oob"))
                }
            });
            if in_borrowed {
                out_handles.push(TextureHandle::decode_pair(handle_res?, via_header_index));
                continue;
            }
        }
        return read_stage_tex_handles_slow(
            stage,
            &bindings[idx..],
            stage_cbufs,
            already_fetched_cbufs,
            native_root_tables,
            tex_cb_index,
            via_header_index,
            cbuf_cache,
            bus,
            out_handles,
        );
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "cold fallback for texture handles stored outside already-fetched stage constant buffers"
)]
fn read_stage_tex_handles_slow(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    already_fetched_cbufs: &[(ShaderStage, u32, CbufData)],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    cbuf_cache: Option<&mut CbufReadCache>,
    bus: &mut dyn GpuMemoryBus,
    out_handles: &mut Vec<(u32, u32)>,
) -> Result<(), GpuExecError> {
    const STACK_BATCH_CAP: usize = 256;
    const CBUF_CACHE_BATCH_CAP: usize = 4096;
    enum CachedTexCbSlice<'a> {
        Borrowed(&'a [u8]),
        Cached {
            base_off: u32,
            data: CbufData,
        },
        Stack {
            base_off: u32,
            len: u16,
            buf: [u8; STACK_BATCH_CAP],
        },
        None,
    }
    let mut cbuf_cache = cbuf_cache;
    let mut cached_slot: Option<(u32, Maxwell3dConstBufferBinding, CachedTexCbSlice<'_>)> = None;
    for tex in bindings {
        let cb_slot = tex.cbuf_binding.unwrap_or(tex_cb_index);
        let handle = if NativeRootTables::is_bank(cb_slot) {
            viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_tex_handle_oob",
                )
            })?
        } else {
            let need_refresh = !matches!(cached_slot, Some((s, _, _)) if s == cb_slot);
            if need_refresh {
                let cb_idx = usize::try_from(cb_slot)
                    .ok()
                    .filter(|&i| i < stage_cbufs.len())
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_tex_cb_out_of_range",
                    ))?;
                let tex_cb = stage_cbufs
                    .get(cb_idx)
                    .and_then(|c| *c)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))?;
                let borrowed = already_fetched_cbufs
                    .iter()
                    .find(|(st, s, _)| *st == stage && *s == cb_slot)
                    .map(|(_, _, data)| data.as_ref());
                let mut min_off = u32::MAX;
                let mut max_end = 0u32;
                let mut word_reads = 0usize;
                if bindings.len() == 1 {
                    let (w0, w1_opt) =
                        viberden_shader::ir::handle_word_offsets(tex.cbuf_byte_offset);
                    min_off = w0;
                    max_end = w0.saturating_add(4);
                    word_reads = 1;
                    if let Some(w1) = w1_opt {
                        min_off = min_off.min(w1);
                        max_end = max_end.max(w1.saturating_add(4));
                        word_reads = 2;
                    }
                } else {
                    for b in bindings {
                        if b.cbuf_binding.unwrap_or(tex_cb_index) == cb_slot {
                            let (w0, w1_opt) =
                                viberden_shader::ir::handle_word_offsets(b.cbuf_byte_offset);
                            min_off = min_off.min(w0);
                            max_end = max_end.max(w0.saturating_add(4));
                            word_reads = word_reads.saturating_add(1);
                            if let Some(w1) = w1_opt {
                                min_off = min_off.min(w1);
                                max_end = max_end.max(w1.saturating_add(4));
                                word_reads = word_reads.saturating_add(1);
                            }
                        }
                    }
                }
                let slice_kind = if let Some(sl) = borrowed
                    && max_end <= tex_cb.size
                    && usize::try_from(max_end).is_ok_and(|end| end <= sl.len())
                {
                    CachedTexCbSlice::Borrowed(sl)
                } else if min_off < max_end
                    && max_end <= tex_cb.size
                    && tex_cb.address.get() != 0
                    && let Ok(span_usize) = usize::try_from(max_end.saturating_sub(min_off))
                    && span_usize <= CBUF_CACHE_BATCH_CAP
                    && let Some(addr) = tex_cb.address.checked_add(ByteLen::new(u64::from(min_off)))
                {
                    if let Some(cache) = cbuf_cache.as_deref_mut()
                        && let Some(data) = cache.read_cached_span_fast(addr, span_usize, bus)
                    {
                        CachedTexCbSlice::Cached {
                            base_off: min_off,
                            data,
                        }
                    } else if word_reads >= 2
                        && span_usize <= STACK_BATCH_CAP
                        && let Ok(len_u16) = u16::try_from(span_usize)
                    {
                        let mut buf = [0u8; STACK_BATCH_CAP];
                        if let Some(dst) = buf.get_mut(..span_usize)
                            && bus.read_gpu(addr, dst).is_ok()
                        {
                            CachedTexCbSlice::Stack {
                                base_off: min_off,
                                len: len_u16,
                                buf,
                            }
                        } else if let Some(sl) = borrowed {
                            CachedTexCbSlice::Borrowed(sl)
                        } else {
                            CachedTexCbSlice::None
                        }
                    } else if let Some(sl) = borrowed {
                        CachedTexCbSlice::Borrowed(sl)
                    } else {
                        CachedTexCbSlice::None
                    }
                } else if let Some(sl) = borrowed {
                    CachedTexCbSlice::Borrowed(sl)
                } else {
                    CachedTexCbSlice::None
                };
                cached_slot = Some((cb_slot, tex_cb, slice_kind));
            }
            let Some((_, tex_cb, ref slice_kind)) = cached_slot else {
                return Err(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"));
            };
            viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                let end_u64 = u64::from(offset)
                    .checked_add(4)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_tex_handle_oob"))?;
                if end_u64 <= u64::from(tex_cb.size) {
                    match slice_kind {
                        CachedTexCbSlice::Borrowed(data) => {
                            if let (Ok(start), Ok(end)) =
                                (usize::try_from(offset), usize::try_from(end_u64))
                                && let Some(chunk) = data.get(start..end)
                            {
                                let mut raw = [0u8; 4];
                                raw.copy_from_slice(chunk);
                                return Ok(u32::from_le_bytes(raw));
                            }
                        }
                        CachedTexCbSlice::Cached { base_off, data } => {
                            if offset >= *base_off
                                && let (Ok(start), Ok(end)) = (
                                    usize::try_from(offset.saturating_sub(*base_off)),
                                    usize::try_from(
                                        offset.saturating_sub(*base_off).saturating_add(4),
                                    ),
                                )
                                && let Some(chunk) = data.as_slice().get(start..end)
                            {
                                let mut raw = [0u8; 4];
                                raw.copy_from_slice(chunk);
                                return Ok(u32::from_le_bytes(raw));
                            }
                        }
                        CachedTexCbSlice::Stack { base_off, len, buf } => {
                            if offset >= *base_off
                                && let (Ok(start), Ok(end)) = (
                                    usize::try_from(offset.saturating_sub(*base_off)),
                                    usize::try_from(
                                        offset.saturating_sub(*base_off).saturating_add(4),
                                    ),
                                )
                                && end <= usize::from(*len)
                                && let Some(chunk) = buf.get(start..end)
                            {
                                let mut raw = [0u8; 4];
                                raw.copy_from_slice(chunk);
                                return Ok(u32::from_le_bytes(raw));
                            }
                        }
                        CachedTexCbSlice::None => {}
                    }
                }
                read_cbuf_word(&tex_cb, offset, "maxwell3d_tex_handle_oob", bus)
            })?
        };
        out_handles.push(TextureHandle::decode_pair(handle, via_header_index));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared TIC/TSC descriptor resolver supporting both Exact and Resident RT-as-texture paths"
)]
pub(super) fn fetch_maxwell_textures_2d_inner(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_inner_diag(
        stage,
        bindings,
        stage_cbufs,
        native_root_tables,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        turing_gob_swap,
        bus,
        cache,
        null_tex_counter,
        scratch,
        resident_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        true,
    )
}

pub(super) const MAX_MEMO_WATCHED_PAGES: usize = 64;
const MAX_MEMO_DESC_WORDS: usize = 32;

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag says whether one kind of dependency is complete"
)]
pub(super) struct StageWatchedEpochs<'a> {
    pub(super) regions: &'a mut Vec<(usize, u64)>,
    pub(super) all_regions_ok: bool,
    pub(super) pages: &'a mut Vec<(PageIndex, ContentEpoch)>,
    pub(super) pages_bloom: [u64; 4],
    pub(super) all_pages_ok: bool,
    pub(super) tex_pages: &'a mut Vec<(PageIndex, ContentEpoch)>,
    pub(super) tex_pages_bloom: [u64; 4],
    pub(super) all_tex_pages_ok: bool,
    /// Remains `true` as long as every watched TIC/TSC descriptor page and every static texture
    /// pixel range is strictly RO-`Armed` (independent of the 64-page memo cap), allowing lock-free
    /// `armed_invalidation_epoch` validation even for large 2K/4K textures.
    pub(super) all_pages_armed: bool,
    pub(super) desc_words: &'a mut Vec<(GpuVAddr, [u32; 8])>,
    pub(super) all_desc_words_ok: bool,
    /// The memory that the headers name, also when no texture was made of it.
    pub(super) memory: &'a mut Vec<(GpuVAddr, ByteLen)>,
    pub(super) all_memory_ok: bool,
}

impl StageWatchedEpochs<'_> {
    #[inline]
    fn bloom_slot(page: PageIndex) -> (usize, u64) {
        let h = page.get().wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56;
        let word = ((h >> 6) & 3) as usize;
        let bit = 1_u64.wrapping_shl((h & 63) as u32);
        (word, bit)
    }

    fn bloom_contains(bloom: &[u64; 4], page: PageIndex) -> bool {
        let (word, bit) = Self::bloom_slot(page);
        bloom.get(word).is_some_and(|w| w & bit != 0)
    }

    fn bloom_insert(bloom: &mut [u64; 4], page: PageIndex) {
        let (word, bit) = Self::bloom_slot(page);
        if let Some(w) = bloom.get_mut(word) {
            *w |= bit;
        }
    }

    fn push_region(&mut self, pair: (usize, u64)) {
        if self.all_regions_ok && !self.regions.iter().any(|&(r, _)| r == pair.0) {
            if self.regions.len() >= RegionEpochs::MAX_TRACKED_REGIONS {
                self.all_regions_ok = false;
            } else {
                self.regions.push(pair);
            }
        }
    }

    #[inline]
    fn push_page(&mut self, stamp: (PageIndex, ContentEpoch)) {
        if !self.all_pages_ok {
            return;
        }
        if Self::bloom_contains(&self.pages_bloom, stamp.0)
            && self.pages.iter().any(|&(p, _)| p == stamp.0)
        {
            return;
        }
        if self.pages.len() >= MAX_MEMO_WATCHED_PAGES {
            self.all_pages_ok = false;
        } else {
            Self::bloom_insert(&mut self.pages_bloom, stamp.0);
            self.pages.push(stamp);
        }
    }

    pub(super) fn push_tex_pages(&mut self, stamps: &[(PageIndex, ContentEpoch)]) {
        if stamps.is_empty() {
            self.all_pages_ok = false;
            self.all_tex_pages_ok = false;
            self.all_pages_armed = false;
            return;
        }
        if !self.all_pages_ok && !self.all_tex_pages_ok {
            return;
        }
        if stamps.len() > MAX_MEMO_WATCHED_PAGES {
            self.all_pages_ok = false;
            self.all_tex_pages_ok = false;
            return;
        }
        if self.all_tex_pages_ok && self.tex_pages.is_empty() {
            self.tex_pages.extend_from_slice(stamps);
            for &(p, _) in stamps {
                Self::bloom_insert(&mut self.tex_pages_bloom, p);
            }
            if self.all_pages_ok {
                if self.pages.is_empty() {
                    self.pages.extend_from_slice(stamps);
                    self.pages_bloom = self.tex_pages_bloom;
                } else {
                    for &stamp in stamps {
                        if !self.all_pages_ok {
                            break;
                        }
                        self.push_page(stamp);
                    }
                }
            }
            return;
        }
        for &stamp in stamps {
            if !self.all_pages_ok && !self.all_tex_pages_ok {
                break;
            }
            self.push_page(stamp);
            if self.all_tex_pages_ok
                && (!Self::bloom_contains(&self.tex_pages_bloom, stamp.0)
                    || !self.tex_pages.iter().any(|&(p, _)| p == stamp.0))
            {
                if self.tex_pages.len() >= MAX_MEMO_WATCHED_PAGES {
                    self.all_tex_pages_ok = false;
                } else {
                    Self::bloom_insert(&mut self.tex_pages_bloom, stamp.0);
                    self.tex_pages.push(stamp);
                }
            }
        }
    }

    fn push_desc_words(&mut self, entry: (GpuVAddr, [u32; 8])) {
        if self.all_desc_words_ok && !self.desc_words.iter().any(|&(va, _)| va == entry.0) {
            if self.desc_words.len() >= MAX_MEMO_DESC_WORDS {
                self.all_desc_words_ok = false;
            } else {
                self.desc_words.push(entry);
            }
        }
    }

    /// The memory of one header: `None` when that is not known.
    fn push_memory(&mut self, memory: Option<(GpuVAddr, u64)>) {
        match memory {
            Some((address, len)) => self.memory.push((address, ByteLen::new(len))),
            None => self.all_memory_ok = false,
        }
    }

    fn mark_uncovered(&mut self) {
        self.all_memory_ok = false;
        self.all_regions_ok = false;
        self.all_pages_ok = false;
        self.all_tex_pages_ok = false;
        self.all_pages_armed = false;
        self.all_desc_words_ok = false;
    }
}

/// Watched 32-byte TIC/TSC descriptor word with optional pre-resolved physical address.
pub(super) type WatchedDescWord = (GpuVAddr, Option<u64>, [u8; 32]);

pub(super) fn validate_desc_words(
    desc_words: &[WatchedDescWord],
    bus: &mut dyn GpuMemoryBus,
) -> bool {
    let n = desc_words.len();
    if n > 1 && n <= 32 && desc_words.iter().all(|w| w.1.is_some()) {
        macro_rules! check_batch {
            ($cap:expr) => {{
                let mut pairs = [(0_u64, [0_u8; 32]); $cap];
                for (idx, &(_, phys_opt, expected_bytes)) in desc_words.iter().enumerate() {
                    if let (Some(slot), Some(pa)) = (pairs.get_mut(idx), phys_opt) {
                        *slot = (pa, expected_bytes);
                    }
                }
                if let Some(slice) = pairs.get(..n)
                    && let Some(eq) = bus.all_physical_desc_words_equal(slice)
                {
                    return eq;
                }
            }};
        }
        if n <= 4 {
            check_batch!(4);
        } else if n <= 12 {
            check_batch!(12);
        } else {
            check_batch!(32);
        }
    }
    let mut raw = [0u8; 32];
    for &(va, phys_opt, expected_bytes) in desc_words {
        if let Some(pa) = phys_opt
            && let Some(eq) = bus.bytes_equal_physical(pa, &expected_bytes)
        {
            if !eq {
                return false;
            }
            continue;
        }
        if bus.read_gpu(va, &mut raw).is_err() {
            return false;
        }
        if raw != expected_bytes {
            return false;
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared TIC/TSC descriptor resolver supporting Exact, Resident RT-as-texture, DescriptorPoolCache, and StageTexBankMemo"
)]
#[expect(
    clippy::too_many_lines,
    reason = "decodes, validates and fetches the textures of a stage in order"
)]
pub(super) fn fetch_maxwell_textures_2d_inner_diag(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    last_vk_error: Option<&mut Option<String>>,
    out_watched_ranges: Option<&mut Vec<(GpuVAddr, ByteLen)>>,
    out_watched_epochs: Option<&mut StageWatchedEpochs<'_>>,
    pre_read_handles: Option<&[(u32, u32)]>,
    desc_pool_cache: Option<&mut DescriptorPoolCache>,
    inline_epochs: Option<&InlinePageEpochTable>,
    is_verify_mode: bool,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    let mut out = Vec::with_capacity(bindings.len());
    fetch_maxwell_textures_2d_into(
        stage,
        bindings,
        stage_cbufs,
        native_root_tables,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        turing_gob_swap,
        bus,
        cache,
        null_tex_counter,
        scratch,
        resident_ctx,
        last_vk_error,
        out_watched_ranges,
        out_watched_epochs,
        pre_read_handles,
        desc_pool_cache,
        inline_epochs,
        is_verify_mode,
        &mut out,
    )?;
    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "appends resolved textures directly into caller Vec to avoid per-stage heap churn"
)]
pub(super) fn fetch_maxwell_textures_2d_into(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    mut cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    mut scratch: Option<&mut DrawScratchBuffers>,
    mut resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    mut last_vk_error: Option<&mut Option<String>>,
    mut out_watched_ranges: Option<&mut Vec<(GpuVAddr, ByteLen)>>,
    mut out_watched_epochs: Option<&mut StageWatchedEpochs<'_>>,
    pre_read_handles: Option<&[(u32, u32)]>,
    mut desc_pool_cache: Option<&mut DescriptorPoolCache>,
    inline_epochs: Option<&InlinePageEpochTable>,
    is_verify_mode: bool,
    out: &mut Vec<DecodedTexture2d>,
) -> Result<(), GpuExecError> {
    if bindings.is_empty() {
        return Ok(());
    }
    let base_binding = texture_2d_descriptor_binding(stage, 0);
    let pool_cache_global = desc_pool_cache
        .as_deref_mut()
        .and_then(|pc| pc.sync_mapping(bus));
    let dirty_ssbos_arc = cache.as_deref().map(|c| Arc::clone(&c.dirty_ssbos));
    let mut pool_epochs = match (pool_cache_global, dirty_ssbos_arc.as_deref()) {
        (Some(g), Some(ds)) => Some(DescPoolEpochs::capture(g, bus, ds, inline_epochs)),
        _ => None,
    };
    let mut cur_armed_fs = bus.armed_invalidation_epoch();
    let mut stage_writes_seen = WritesSeen::now(bus);
    let cur_evict_gen = cache.as_deref().map(|c| c.eviction_gen);
    let resident_dirty_snap = resident_ctx.as_deref().map(|rctx| {
        (
            rctx.land_handle.dirty_surface_generation(),
            rctx.land_handle.dirty_surface_count(),
        )
    });

    for (bind_idx, tex) in bindings.iter().enumerate() {
        let cb_slot = tex.cbuf_binding.unwrap_or(tex_cb_index);
        let slot = tex
            .binding
            .checked_sub(base_binding)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tex_slot_invalid"))?;
        if slot >= MAX_TEXTURE_2D_SLOTS {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tex_slot_invalid"));
        }
        let (header_id, sampler_id) = if let Some(handles) = pre_read_handles
            && let Some(&pair) = handles.get(bind_idx)
        {
            pair
        } else {
            let handle = if NativeRootTables::is_bank(cb_slot) {
                viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                    read_native_root_table_word(
                        native_root_tables,
                        cb_slot,
                        offset,
                        "maxwell3d_tex_handle_oob",
                    )
                })?
            } else {
                let cb_idx = usize::try_from(cb_slot)
                    .ok()
                    .filter(|&i| i < stage_cbufs.len())
                    .ok_or(GpuExecError::InvalidSurface(
                        "maxwell3d_tex_cb_out_of_range",
                    ))?;
                let tex_cb = stage_cbufs
                    .get(cb_idx)
                    .and_then(|c| *c)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))?;
                if let Some(wr) = out_watched_ranges.as_deref_mut()
                    && let Some(va) = tex_cb
                        .address
                        .checked_add(ByteLen::new(u64::from(tex.cbuf_byte_offset)))
                {
                    wr.push((va, ByteLen::new(8)));
                }
                viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
                    read_cbuf_word(&tex_cb, offset, "maxwell3d_tex_handle_oob", bus)
                })?
            };
            TextureHandle::decode_pair(handle, via_header_index)
        };

        let effective_sampler_limit = if via_header_index {
            header_pool.limit
        } else {
            sampler_pool.limit
        };
        let sampler = if sampler_pool.address.get() == 0 || sampler_id > effective_sampler_limit {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            Maxwell3dSamplerConfig::default()
        } else {
            if let Some(wr) = out_watched_ranges.as_deref_mut()
                && let Some(va) = sampler_pool
                    .address
                    .checked_add(ByteLen::new(u64::from(sampler_id).saturating_mul(32)))
            {
                wr.push((va, ByteLen::new(32)));
            }
            let mut effective_sampler_pool = sampler_pool;
            effective_sampler_pool.limit = effective_sampler_limit;
            let cached_sampler = if let (Some(pc), Some(ep), Some(c)) = (
                desc_pool_cache.as_deref_mut(),
                pool_epochs,
                cache.as_deref(),
            ) {
                pc.get_sampler(
                    effective_sampler_pool,
                    sampler_id,
                    ep,
                    inline_epochs,
                    &c.dirty_ssbos,
                    bus,
                )?
            } else {
                None
            };
            if let Some((cfg, reg_info, page_stamp, desc_entry)) = cached_sampler {
                if let Some(we) = out_watched_epochs.as_deref_mut() {
                    we.push_region(reg_info);
                    we.push_page(page_stamp);
                    we.push_desc_words(desc_entry);
                }
                cfg
            } else {
                if let Some(we) = out_watched_epochs.as_deref_mut() {
                    we.mark_uncovered();
                }
                let sampler_words = read_descriptor_words(effective_sampler_pool, sampler_id, bus)?;
                if sampler_words == [0u32; 8] {
                    Maxwell3dSamplerConfig::default()
                } else {
                    let tsc = TscDescriptor::decode(sampler_words)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tsc"))?;
                    build_sampler_from_tsc(&tsc)?
                }
            }
        };
        if header_pool.address.get() != 0
            && header_id <= header_pool.limit
            && let Some(wr) = out_watched_ranges.as_deref_mut()
            && let Some(va) = header_pool
                .address
                .checked_add(ByteLen::new(u64::from(header_id).saturating_mul(32)))
        {
            wr.push((va, ByteLen::new(32)));
        }

        if header_pool.address.get() != 0
            && header_id <= header_pool.limit
            && let (Some(pc), Some(ep), Some(dirty_ssbos_ref)) = (
                desc_pool_cache.as_deref_mut(),
                pool_epochs,
                dirty_ssbos_arc.as_deref(),
            )
            && let Some((tic_slot, tic_reg_info, tic_page_stamp, tic_desc_entry)) = pc
                .get_tic_slot_mut(
                    header_pool,
                    header_id,
                    ep,
                    inline_epochs,
                    dirty_ssbos_ref,
                    bus,
                    last_vk_error.as_deref_mut(),
                )?
        {
            if let Some(we) = out_watched_epochs.as_deref_mut() {
                we.push_region(tic_reg_info);
                we.push_page(tic_page_stamp);
                we.push_desc_words(tic_desc_entry);
                match &*tic_slot {
                    CachedTicSlot::Null { .. } => {}
                    CachedTicSlot::Unmapped { .. } => we.push_memory(None),
                    CachedTicSlot::Decoded { tic, .. } if tic.address.get() == 0 => {}
                    CachedTicSlot::Decoded { tic, footprint, .. } => {
                        we.push_memory(footprint.map(|len| (tic.address, len)));
                    }
                }
            }
            match tic_slot {
                CachedTicSlot::Null { .. } | CachedTicSlot::Unmapped { .. } => {
                    if let Some(c) = null_tex_counter {
                        c.fetch_add(1, Ordering::Relaxed);
                    }
                    out.push(make_null_decoded_texture_2d(
                        stage, slot, tex.target, sampler,
                    ));
                    continue;
                }
                CachedTicSlot::Decoded {
                    header_words,
                    tic,
                    footprint,
                    phys_ranges,
                    first_phys,
                    fast_static,
                    fast_resident,
                } => {
                    if !tex.query_only && tic.address.get() == 0 {
                        if let Some(c) = null_tex_counter {
                            c.fetch_add(1, Ordering::Relaxed);
                        }
                        out.push(make_null_decoded_texture_2d(
                            stage, slot, tex.target, sampler,
                        ));
                        continue;
                    }
                    if !is_verify_mode
                        && !tex.query_only
                        && let Some(rctx) = resident_ctx.as_deref_mut()
                        && rctx.topology_epoch != 0
                        && let Some(fr) = fast_resident.as_mut()
                    {
                        let epochs_valid = revalidate_fast_resident(
                            fr,
                            tex.target,
                            rctx.topology_epoch,
                            rctx.land_epoch,
                            rctx.surfaces,
                            bus,
                        );
                        if epochs_valid && fr.target == tex.target {
                            if let Some(p) = rctx.perf {
                                p.fast_res_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            if !fr.dirty_on_gpu {
                                rctx.any_clean_resident_hit = true;
                            }
                            let source = match &fr.source {
                                CachedResidentTexFastSource::Single {
                                    handle,
                                    image_id,
                                    surface_key,
                                    copy_extent,
                                    ..
                                } => {
                                    let is_feedback = ranges_overlap(
                                        &surface_key.phys_ranges,
                                        rctx.active_write_ranges,
                                    );
                                    if is_feedback || copy_extent.is_some() {
                                        if let Some((cw, ch)) = *copy_extent
                                            && let Some(&(fp, _)) = surface_key.phys_ranges.first()
                                            && (cw < surface_key.width || ch < surface_key.height)
                                            && super::resident_textures::is_same_block_linear_footprint(
                                                surface_key,
                                                cw,
                                                ch,
                                            )
                                        {
                                            rctx.out_learned_extents.push((
                                                fp,
                                                surface_key.width,
                                                surface_key.height,
                                                cw,
                                                ch,
                                            ));
                                        }
                                        rctx.feedback_copies.fetch_add(1, Ordering::Relaxed);
                                        ResidentTexSource::FeedbackCopy {
                                            handle: *handle,
                                            image_id: Some(*image_id),
                                            surface_key: surface_key.clone(),
                                            vk_format: fr.vk_format,
                                            aspect: fr.aspect,
                                            swizzle: fr.swizzle,
                                            copy_extent: *copy_extent,
                                        }
                                    } else {
                                        rctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
                                        ResidentTexSource::Direct {
                                            handle: *handle,
                                            image_id: Some(*image_id),
                                            surface_key: surface_key.clone(),
                                            vk_format: fr.vk_format,
                                            aspect: fr.aspect,
                                            swizzle: fr.swizzle,
                                        }
                                    }
                                }
                                CachedResidentTexFastSource::MipChain {
                                    mips,
                                    mip_levels,
                                    array_layers,
                                    cube_compatible,
                                    ..
                                } => {
                                    rctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
                                    ResidentTexSource::MipChainAssemble {
                                        mips: Arc::clone(mips),
                                        guest_levels: Arc::default(),
                                        mip_levels: *mip_levels,
                                        array_layers: *array_layers,
                                        cube_compatible: *cube_compatible,
                                        vk_format: fr.vk_format,
                                        aspect: fr.aspect,
                                        swizzle: fr.swizzle,
                                    }
                                }
                            };
                            rctx.push_binding(
                                ResidentTexBinding {
                                    stage,
                                    slot,
                                    sampler,
                                    source,
                                    view_type: fr.view_type,
                                    sample_grid: fr.sample_grid,
                                },
                                fr.normalized_coords,
                            );
                            rctx.out_guest_ranges.extend_from_slice(&fr.guest_ranges);
                            continue;
                        }
                        if !epochs_valid {
                            *fast_resident = None;
                        }
                        if let Some(p) = rctx.perf {
                            p.fast_res_misses.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if !is_verify_mode
                        && !tex.query_only
                        && tic.res_min_mip_level == 0
                        && let Some(cur_evict_gen) = cur_evict_gen
                        && let Some(fs) = fast_static.as_mut()
                    {
                        let epochs_ok = fast_static_evict_ok(
                            &mut fs.eviction_gen,
                            cur_evict_gen,
                            fs.template.content_id,
                            cache.as_deref(),
                        ) && ((fs.armed_invalidation_epoch.is_some()
                            && cur_armed_fs == fs.armed_invalidation_epoch)
                            || fs.region_epochs.is_valid(bus)
                            || (!fs.page_stamps.is_empty() && {
                                let ws = WritesSeen::now(bus);
                                let fresh_armed = bus.armed_invalidation_epoch();
                                let valid = bus.validate_gpu_page_epochs(&fs.page_stamps);
                                if valid {
                                    fs.region_epochs.follow(ws, bus);
                                    fs.armed_invalidation_epoch = fresh_armed;
                                    cur_armed_fs = fresh_armed;
                                    stage_writes_seen = ws;
                                }
                                valid
                            }));
                        if !epochs_ok {
                            if let Some(p) = resident_ctx.as_deref().and_then(|r| r.perf) {
                                p.fast_stat_miss_epochs.fetch_add(1, Ordering::Relaxed);
                            }
                            *fast_static = None;
                        } else if fs.target == tex.target
                            && !(ep.may_overlap_dirty_va(tic.address.get(), footprint.unwrap_or(0))
                                && dirty_ssbos_ref
                                    .overlaps_exact_va(tic.address.get(), footprint.unwrap_or(0)))
                        {
                            let (fp_ok, dirty_ok) = if let (Some(rctx), Some((cur_dirty_gen, dirty_count))) =
                                (resident_ctx.as_deref(), resident_dirty_snap)
                            {
                                fast_static_fp_dirty_ok(
                                    fs,
                                    *first_phys,
                                    phys_ranges.as_deref(),
                                    rctx.topology_epoch,
                                    rctx.surfaces.list().is_empty(),
                                    |fp| rctx.surfaces.starting_at(fp).next().is_none(),
                                    cur_dirty_gen,
                                    dirty_count,
                                    |pr| rctx.land_handle.overlaps_dirty_phys_ranges(pr),
                                )
                            } else {
                                (true, true)
                            };
                            if fp_ok && dirty_ok {
                                if let Some(p) = resident_ctx.as_deref().and_then(|r| r.perf) {
                                    p.fast_stat_hits.fetch_add(1, Ordering::Relaxed);
                                }
                                if let Some(we) = out_watched_epochs.as_deref_mut() {
                                    if we.all_regions_ok
                                        && !fs.region_epochs.append_unique_regions(we.regions)
                                    {
                                        we.all_regions_ok = false;
                                    }
                                    we.push_tex_pages(&fs.page_stamps);
                                }
                                let mut d = fs.template.clone();
                                d.stage = stage;
                                d.slot = slot;
                                d.sampler = sampler;
                                out.push(d);
                                continue;
                            } else if let Some(p) = resident_ctx.as_deref().and_then(|r| r.perf) {
                                if fp_ok {
                                    p.fast_stat_miss_dirty.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    p.fast_stat_miss_fp.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        } else if let Some(p) = resident_ctx.as_deref().and_then(|r| r.perf) {
                            p.fast_stat_miss_ssbo.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let pre_words = *header_words;
                    let pre_decode_armed = cur_armed_fs;
                    let pre_decode_writes = stage_writes_seen;
                    let pre_res_bind_len =
                        resident_ctx.as_deref().map_or(0, |r| r.out_bindings.len());
                    let pre_res_range_len = resident_ctx
                        .as_deref()
                        .map_or(0, |r| r.out_guest_ranges.len());
                    if let Some(decoded) = resolve_tic_texture(
                        stage,
                        slot,
                        tex.target,
                        tex.query_only,
                        tex.binding,
                        header_pool,
                        header_id,
                        Some(pre_words),
                        sampler,
                        turing_gob_swap,
                        false,
                        bus,
                        cache.as_deref_mut(),
                        null_tex_counter,
                        scratch.as_deref_mut(),
                        resident_ctx.as_deref_mut(),
                        last_vk_error.as_deref_mut(),
                    )? {
                        if !is_verify_mode
                            && !tex.query_only
                            && tic.res_min_mip_level == 0
                            && decoded.content_id != 0
                            && let Some(c) = cache.as_deref()
                            && c.is_uploaded(decoded.content_id)
                        {
                            if phys_ranges.is_none()
                                && let Some(fp) = *footprint
                                && let Some(rctx) = resident_ctx.as_deref_mut()
                                && let Ok(pr) = rctx.phys_range_cache.resolve(
                                    tic.address,
                                    ByteLen::new(fp),
                                    bus,
                                )
                                && !pr.is_empty()
                            {
                                *first_phys = pr.first().map(|&(s, _)| s);
                                *phys_ranges = Some(pr);
                            }
                            let region_epochs = c.region_epochs_for_content_id(decoded.content_id);
                            let page_stamps = c.page_stamps_for_content_id(decoded.content_id);
                            if !region_epochs.is_empty() && first_phys.is_some() {
                                let verified_no_dirty_gen = resident_ctx
                                    .as_deref()
                                    .filter(|rctx| rctx.land_handle.dirty_surface_count() == 0)
                                    .map_or(u64::MAX, |rctx| {
                                        rctx.land_handle.dirty_surface_generation()
                                    });
                                let mut template = decoded.clone();
                                template.pixels = Texels::none();
                                *fast_static = Some(Box::new(CachedStaticTexFast {
                                    target: tex.target,
                                    eviction_gen: c.eviction_gen,
                                    verified_no_dirty_gen,
                                    verified_no_surface_topo_epoch: 0,
                                    armed_invalidation_epoch: (!page_stamps.is_empty())
                                        .then_some(pre_decode_armed)
                                        .flatten(),
                                    region_epochs,
                                    page_stamps,
                                    template,
                                }));
                            }
                        }
                        out.push(decoded);
                    } else if !is_verify_mode
                        && !tex.query_only
                        && let Some(rctx) = resident_ctx.as_deref()
                        && rctx.topology_epoch != 0
                        && rctx.out_bindings.len() == pre_res_bind_len.saturating_add(1)
                        && let Some(binding) = rctx.out_bindings.last()
                    {
                        let normalized_coords =
                            rctx.out_normalized.last().copied().unwrap_or(false);
                        match &binding.source {
                            ResidentTexSource::Direct {
                                handle,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                                ..
                            } => {
                                if let Some(snap) = rctx.surfaces.get(surface_key) {
                                    let region_epochs = if snap.dirty_on_gpu {
                                        RegionEpochs::None
                                    } else {
                                        RegionEpochs::capture(bus, &snap.page_stamps)
                                            .read_since(pre_decode_writes, bus)
                                    };
                                    if snap.dirty_on_gpu || !region_epochs.is_empty() {
                                        let phys_bounds =
                                            phys_ranges_bounds(&surface_key.phys_ranges);
                                        *fast_resident = Some(Box::new(CachedResidentTexFast {
                                            target: tex.target,
                                            topology_epoch: rctx.topology_epoch,
                                            land_epoch: rctx.land_epoch,
                                            seen_changes: rctx
                                                .surfaces
                                                .changes()
                                                .map(crate::by_address::RecentChanges::now),
                                            phys_bounds,
                                            dirty_on_gpu: snap.dirty_on_gpu,
                                            armed_invalidation_epoch: (!snap.dirty_on_gpu
                                                && !snap.page_stamps.is_empty())
                                            .then_some(pre_decode_armed)
                                            .flatten(),
                                            region_epochs,
                                            page_stamps: if snap.dirty_on_gpu {
                                                super::worker::empty_page_stamps()
                                            } else {
                                                Arc::clone(&snap.page_stamps)
                                            },
                                            source: CachedResidentTexFastSource::Single {
                                                handle: *handle,
                                                image_id: snap.image_id,
                                                surface_key: surface_key.clone(),
                                                copy_extent: None,
                                            },
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: binding.view_type,
                                            sample_grid: binding.sample_grid,
                                            normalized_coords,
                                            guest_ranges: Arc::from(
                                                rctx.out_guest_ranges
                                                    .get(pre_res_range_len..)
                                                    .unwrap_or_default(),
                                            ),
                                        }));
                                    }
                                }
                            }
                            ResidentTexSource::FeedbackCopy {
                                handle,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                                copy_extent,
                                ..
                            } => {
                                if let Some(snap) = rctx.surfaces.get(surface_key) {
                                    let region_epochs = if snap.dirty_on_gpu {
                                        RegionEpochs::None
                                    } else {
                                        RegionEpochs::capture(bus, &snap.page_stamps)
                                            .read_since(pre_decode_writes, bus)
                                    };
                                    if snap.dirty_on_gpu || !region_epochs.is_empty() {
                                        let phys_bounds =
                                            phys_ranges_bounds(&surface_key.phys_ranges);
                                        *fast_resident = Some(Box::new(CachedResidentTexFast {
                                            target: tex.target,
                                            topology_epoch: rctx.topology_epoch,
                                            land_epoch: rctx.land_epoch,
                                            seen_changes: rctx
                                                .surfaces
                                                .changes()
                                                .map(crate::by_address::RecentChanges::now),
                                            phys_bounds,
                                            dirty_on_gpu: snap.dirty_on_gpu,
                                            armed_invalidation_epoch: (!snap.dirty_on_gpu
                                                && !snap.page_stamps.is_empty())
                                            .then_some(pre_decode_armed)
                                            .flatten(),
                                            region_epochs,
                                            page_stamps: if snap.dirty_on_gpu {
                                                super::worker::empty_page_stamps()
                                            } else {
                                                Arc::clone(&snap.page_stamps)
                                            },
                                            source: CachedResidentTexFastSource::Single {
                                                handle: *handle,
                                                image_id: snap.image_id,
                                                surface_key: surface_key.clone(),
                                                copy_extent: *copy_extent,
                                            },
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: binding.view_type,
                                            sample_grid: binding.sample_grid,
                                            normalized_coords,
                                            guest_ranges: Arc::from(
                                                rctx.out_guest_ranges
                                                    .get(pre_res_range_len..)
                                                    .unwrap_or_default(),
                                            ),
                                        }));
                                    }
                                }
                            }
                            ResidentTexSource::MipChainAssemble {
                                mips,
                                guest_levels,
                                mip_levels,
                                array_layers,
                                cube_compatible,
                                vk_format,
                                aspect,
                                swizzle,
                            } => {
                                // Cache dirty-on-GPU mip chains / cubemaps directly on the TIC slot
                                // so IBL/bloom draws bypass per-draw mip layout + snapshot scans.
                                if !rctx.any_clean_resident_hit && guest_levels.is_empty() {
                                    let mut min_p = u64::MAX;
                                    let mut max_p = 0u64;
                                    let mut mip_image_ids = Vec::with_capacity(mips.len());
                                    let mut all_present = true;
                                    for slice in mips.iter() {
                                        if slice.converted.is_some() {
                                            all_present = false;
                                            break;
                                        }
                                        let Some(snap) = rctx.surfaces.get(&slice.surface) else {
                                            all_present = false;
                                            break;
                                        };
                                        mip_image_ids.push(snap.image_id);
                                        let (lo, hi) =
                                            phys_ranges_bounds(&slice.surface.phys_ranges);
                                        if lo < hi {
                                            min_p = min_p.min(lo);
                                            max_p = max_p.max(hi);
                                        }
                                    }
                                    let phys_bounds = if min_p < max_p {
                                        (min_p, max_p)
                                    } else {
                                        (0, 0)
                                    };
                                    if all_present {
                                        *fast_resident = Some(Box::new(CachedResidentTexFast {
                                            target: tex.target,
                                            topology_epoch: rctx.topology_epoch,
                                            land_epoch: rctx.land_epoch,
                                            seen_changes: rctx
                                                .surfaces
                                                .changes()
                                                .map(crate::by_address::RecentChanges::now),
                                            phys_bounds,
                                            dirty_on_gpu: true,
                                            armed_invalidation_epoch: None,
                                            region_epochs: RegionEpochs::None,
                                            page_stamps: super::worker::empty_page_stamps(),
                                            source: CachedResidentTexFastSource::MipChain {
                                                mips: Arc::clone(mips),
                                                mip_image_ids: Arc::from(mip_image_ids),
                                                mip_levels: *mip_levels,
                                                array_layers: *array_layers,
                                                cube_compatible: *cube_compatible,
                                            },
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: binding.view_type,
                                            sample_grid: binding.sample_grid,
                                            normalized_coords,
                                            guest_ranges: Arc::from(
                                                rctx.out_guest_ranges
                                                    .get(pre_res_range_len..)
                                                    .unwrap_or_default(),
                                            ),
                                        }));
                                    }
                                }
                            }
                        }
                    }
                    // Refresh cached epochs after a slow decode/resident resolve so subsequent
                    // bindings in this loop see any armed/write epoch advances.
                    cur_armed_fs = bus.armed_invalidation_epoch();
                    stage_writes_seen = WritesSeen::now(bus);
                    if let Some(ds) = dirty_ssbos_arc.as_deref()
                        && let Some(g) = pool_cache_global
                    {
                        pool_epochs = Some(DescPoolEpochs::capture(g, bus, ds, inline_epochs));
                    }
                    continue;
                }
            }
        } else if header_pool.address.get() != 0
            && header_id <= header_pool.limit
            && let Some(we) = out_watched_epochs.as_deref_mut()
        {
            we.mark_uncovered();
        }

        if let Some(decoded) = resolve_tic_texture(
            stage,
            slot,
            tex.target,
            tex.query_only,
            tex.binding,
            header_pool,
            header_id,
            None,
            sampler,
            turing_gob_swap,
            false,
            bus,
            cache.as_deref_mut(),
            null_tex_counter,
            scratch.as_deref_mut(),
            resident_ctx.as_deref_mut(),
            last_vk_error.as_deref_mut(),
        )? {
            out.push(decoded);
        }
    }
    Ok(())
}

/// Resolves one texture header/sampler pair to a decoded texture, or `None` when it was bound as
/// a resident render target (`resident_ctx.out_bindings`). Shared by constant-buffer handles and
/// the bindless texture heap.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared TIC resolver supporting both Exact and Resident RT-as-texture paths"
)]
pub(super) fn resolve_tic_texture(
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    query_only: bool,
    diag_binding: u32,
    header_pool: Maxwell3dDescriptorPool,
    header_id: u32,
    pre_read_header: Option<[u32; 8]>,
    sampler: Maxwell3dSamplerConfig,
    turing_gob_swap: bool,
    speculative_heap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
    resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    last_vk_error: Option<&mut Option<String>>,
) -> Result<Option<DecodedTexture2d>, GpuExecError> {
    if let Some(p) = resident_ctx.as_deref().and_then(|r| r.perf) {
        p.resolve_tic_calls.fetch_add(1, Ordering::Relaxed);
    }
    let mut resident_ctx = resident_ctx;
    let mut last_vk_error = last_vk_error;
    let mut cache = cache;
    let mut scratch = scratch;
    let shader_target = target;
    let target = target.on_sample_grid();
    if header_pool.address.get() == 0 || header_id > header_pool.limit {
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    }
    let header_words = match pre_read_header {
        Some(words) => words,
        None => read_descriptor_words(header_pool, header_id, bus)?,
    };
    if TicDescriptor::is_null_header(&header_words) {
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    }
    let tic = match TicDescriptor::decode(header_words) {
        Ok(t) => t,
        Err(_) if tic_raw_address_is_unmapped(&header_words, bus) => {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Some(make_null_decoded_texture_2d(
                stage, slot, target, sampler,
            )));
        }
        Err(e) => {
            if let Some(slot) = last_vk_error {
                *slot = Some(format!(
                    "id={header_id} pool=0x{:x} err={e} words=[0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x}]",
                    header_pool.address.get(),
                    header_words[0],
                    header_words[1],
                    header_words[2],
                    header_words[3],
                    header_words[4],
                    header_words[5],
                    header_words[6],
                    header_words[7],
                ));
            }
            return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_tic"));
        }
    };
    if (!query_only && tic.address.get() == 0)
        || tic.width == 0
        || tic.height == 0
        || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
    {
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    }
    let sample_grid = tex_sample_grid(&tic, shader_target);
    if sample_grid.is_none() && !tic.normalized_coords && tic.msaa_mode != MsaaMode::Msaa1x1 {
        // Such coordinates count pixels, and the bound image has a texel per sample.
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_msaa_unnormalized",
        });
    }
    if query_only {
        let decoded = decode_tic_metadata_only(&tic)?;
        let Some(decoded) = retarget_decoded_texture(decoded, target) else {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Some(make_null_decoded_texture_2d(
                stage, slot, target, sampler,
            )));
        };
        return Ok(Some(DecodedTexture2d {
            stage,
            slot,
            width: decoded.width,
            height: decoded.height,
            depth: decoded.depth,
            array_layers: decoded.array_layers,
            view_layers: decoded.view_layers,
            mip_levels: decoded.mip_levels,
            target: decoded.target,
            format: PixelFormat::Rgba8Unorm,
            vk_format: decoded.vk_format,
            is_bc: false,
            is_texel_buffer: decoded.is_texel_buffer,
            texel_window: None,
            aspect: decoded.aspect,
            swizzle: decoded.swizzle,
            mip_regions: super::worker::empty_mip_regions(),
            normalized_coords: tic.normalized_coords,
            sample_grid,
            guest_range: None,
            guest_ranges: super::tic::empty_gpu_va_ranges(),
            content_id: 0,
            pixels: Texels::none(),
            astc_gpu_block_dims: None,
            sampler,
        }));
    }
    if target == TexTarget::Color1D
        && let Some(written) = resident_ctx
            .as_deref_mut()
            .and_then(|ctx| ctx.written.as_mut())
        && let Some(window) = written.texels(&tic, bus)
    {
        let decoded = decode_tic_metadata_with_format(&tic)?;
        let range = viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(window.len));
        return Ok(Some(DecodedTexture2d {
            width: decoded.width,
            vk_format: decoded.vk_format,
            is_texel_buffer: true,
            texel_window: Some(window),
            swizzle: decoded.swizzle,
            normalized_coords: tic.normalized_coords,
            sample_grid,
            guest_range: range.ok(),
            pixels: Texels::none(),
            ..make_null_decoded_texture_2d(stage, slot, target, sampler)
        }));
    }
    let pre_resolved_phys = if let Some(res_ctx) = resident_ctx.as_deref_mut() {
        let (bound, phys) = try_resolve_resident_tex_binding(
            &tic,
            stage,
            slot,
            shader_target,
            sampler,
            speculative_heap,
            res_ctx,
            bus,
        )?;
        if bound {
            return Ok(None);
        }
        phys
    } else {
        None
    };

    // `[B1]`: if fallback is taken for a TIC overlapping any dirty resident surface,
    // land those dirty physical ranges first and bypass the `TextureDecodeCache` epoch
    // fast-path so `bus.read_gpu` sees fresh pixels on both CLI and standalone buses.
    let overlaps_dirty_resident = if let Some(overlap_phys) = tic_dirty_overlap_phys_ranges(
        &tic,
        pre_resolved_phys.as_deref(),
        resident_ctx.as_deref_mut(),
        bus,
    ) {
        if !overlap_phys.is_empty()
            && let Some(res_ctx) = resident_ctx
        {
            if speculative_heap && res_ctx.is_covered(slot, &tic, &overlap_phys) {
                return Err(GpuExecError::InvalidSurface(
                    "bindless_heap_transient_alias",
                ));
            }
            if !speculative_heap
                && let Some(cache) = cache.as_deref_mut()
                && let Some(scratch) = scratch.as_deref_mut()
                && try_bind_partly_drawn_texture(
                    &tic,
                    header_words,
                    stage,
                    slot,
                    shader_target,
                    sampler,
                    res_ctx,
                    cache,
                    scratch,
                    bus,
                )?
            {
                return Ok(None);
            }
            let landed = res_ctx
                .land_handle
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                res_ctx
                    .land_handle
                    .count_texture_landing(&tic, res_ctx, &overlap_phys);
            }
        }
        true
    } else {
        false
    };

    let known = cache
        .as_deref_mut()
        .filter(|_| speculative_heap && !overlaps_dirty_resident)
        .and_then(|cache| cache.stand_in(&tic, header_words));
    let decoded_res = if let Some(known) = known {
        Ok(known)
    } else if let Some(c) = cache {
        let _speculative = speculative_heap.then(|| c.heap_read()).flatten();
        if let Some(sc) = scratch {
            c.get_or_decode_with_fast_path(&tic, header_words, bus, sc, overlaps_dirty_resident)
        } else {
            let mut local_scratch = DrawScratchBuffers::default();
            c.get_or_decode_with_fast_path(
                &tic,
                header_words,
                bus,
                &mut local_scratch,
                overlaps_dirty_resident,
            )
        }
    } else {
        read_tic_texture_data_with_gob_swap(&tic, turing_gob_swap, bus)
    };
    let decoded = match decoded_res {
        Ok(d) => d,
        Err(err) => {
            if matches!(
                err,
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_tic_format"
                }
            ) && let Some(slot) = last_vk_error.as_deref_mut()
            {
                *slot = Some(format_tic_diagnostic(&tic));
            }
            if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                && let Some(slot) = last_vk_error
            {
                *slot = Some(format_tic_unmapped_diagnostic(
                    "graphics_sampled_texture",
                    diag_binding,
                    &tic,
                    gpu_va,
                    len,
                ));
            }
            return Err(err);
        }
    };
    let Some(decoded) = retarget_decoded_texture(decoded, target) else {
        // The guest bound another kind of texture: the shader reads zero, as `Vibeden` does.
        if let Some(c) = null_tex_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Some(make_null_decoded_texture_2d(
            stage, slot, target, sampler,
        )));
    };
    let guest_range = decoded.guest_ranges.first().copied().or_else(|| {
        viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(decoded.guest_footprint))
            .ok()
    });
    Ok(Some(DecodedTexture2d {
        stage,
        slot,
        width: decoded.width,
        height: decoded.height,
        depth: decoded.depth,
        array_layers: decoded.array_layers,
        view_layers: decoded.view_layers,
        mip_levels: decoded.mip_levels,
        target: decoded.target,
        format: PixelFormat::Rgba8Unorm,
        vk_format: decoded.vk_format,
        is_bc: decoded.is_bc,
        is_texel_buffer: decoded.is_texel_buffer,
        texel_window: None,
        aspect: decoded.aspect,
        swizzle: decoded.swizzle,
        mip_regions: decoded.mip_regions,
        normalized_coords: tic.normalized_coords,
        sample_grid,
        guest_range,
        guest_ranges: decoded.guest_ranges,
        content_id: decoded.content_id,
        pixels: decoded.pixels,
        astc_gpu_block_dims: decoded.astc_gpu_block_dims,
        sampler,
    }))
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS 2D textures using shared cache, scratch buffer, and error diagnostic"
)]
pub(super) fn fetch_all_draw_textures_2d(
    vs_tex: &[viberden_shader::Texture2dBinding],
    fs_tex: &[viberden_shader::Texture2dBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    via_header_index: bool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: &mut TextureDecodeCache,
    null_tex_counter: &AtomicU64,
    scratch: &mut DrawScratchBuffers,
    mut last_vk_error: Option<&mut Option<String>>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    let root_tables = cmd.native_root_tables.as_deref();
    let mut textures_2d = fetch_maxwell_textures_2d_inner_diag(
        first_stage(cmd),
        vs_tex,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        root_tables,
        cmd.bindless_texture_cb_slot,
        via_header_index,
        cmd.tic_pool,
        cmd.tsc_pool,
        turing_gob_swap,
        bus,
        Some(cache),
        Some(null_tex_counter),
        Some(scratch),
        None,
        last_vk_error.as_deref_mut(),
        None,
        None,
        None,
        None,
        None,
        true,
    )?;
    if let Some(opt) = opt_stages {
        opt.try_for_each_stage(|stage, bg_stage, tr| {
            let mut stage_tex = fetch_maxwell_textures_2d_inner_diag(
                stage,
                &tr.resources.textures_2d,
                stage_const_buffers(cmd, bg_stage),
                root_tables,
                cmd.bindless_texture_cb_slot,
                via_header_index,
                cmd.tic_pool,
                cmd.tsc_pool,
                turing_gob_swap,
                bus,
                Some(cache),
                Some(null_tex_counter),
                Some(scratch),
                None,
                last_vk_error.as_deref_mut(),
                None,
                None,
                None,
                None,
                None,
                true,
            )?;
            textures_2d.append(&mut stage_tex);
            Ok(())
        })?;
    }
    let mut fs_textures = fetch_maxwell_textures_2d_inner_diag(
        ShaderStage::Fragment,
        fs_tex,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        root_tables,
        cmd.bindless_texture_cb_slot,
        via_header_index,
        cmd.tic_pool,
        cmd.tsc_pool,
        turing_gob_swap,
        bus,
        Some(cache),
        Some(null_tex_counter),
        Some(scratch),
        None,
        last_vk_error,
        None,
        None,
        None,
        None,
        None,
        true,
    )?;
    textures_2d.append(&mut fs_textures);
    Ok(textures_2d)
}

pub(crate) const fn is_uint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R16_UINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
    )
}

pub(crate) const fn is_sint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
    )
}

pub(super) fn compute_integer_tex_masks(
    textures: &[DecodedTexture2d],
    first_stage: ShaderStage,
) -> (u128, u128, u128, u128) {
    let (mut vs_unsigned_tex, mut vs_signed_tex, mut fs_unsigned_tex, mut fs_signed_tex) =
        (0u128, 0u128, 0u128, 0u128);
    for tex in textures {
        if tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            if is_uint_vk_format(tex.vk_format) {
                match tex.stage {
                    s if s == first_stage => vs_unsigned_tex |= bit,
                    ShaderStage::Fragment => fs_unsigned_tex |= bit,
                    _ => {}
                }
            } else if is_sint_vk_format(tex.vk_format) {
                match tex.stage {
                    s if s == first_stage => vs_signed_tex |= bit,
                    ShaderStage::Fragment => fs_signed_tex |= bit,
                    _ => {}
                }
            }
        }
    }
    (
        vs_unsigned_tex,
        vs_signed_tex,
        fs_unsigned_tex,
        fs_signed_tex,
    )
}

/// The grid of `tic` when the shader names the sample it reads (`shader_target`).
pub(crate) fn tex_sample_grid(tic: &TicDescriptor, shader_target: TexTarget) -> Option<SampleGrid> {
    shader_target
        .is_ms()
        .then(|| SampleGrid(tic.msaa_mode.sample_grid()))
}

/// The one grid the shaders of a draw or dispatch are translated for, `None` when no shader names
/// a sample.
pub(crate) fn common_sample_grid(
    grids: impl IntoIterator<Item = Option<SampleGrid>>,
) -> Result<Option<SampleGrid>, GpuExecError> {
    let mut common = None;
    for grid in grids.into_iter().flatten() {
        if *common.get_or_insert(grid) != grid {
            return Err(GpuExecError::UnsupportedOp {
                op: "tex_sample_grids_differ",
            });
        }
    }
    Ok(common)
}

pub(super) fn compute_unnormalized_tex_masks(
    textures: &[DecodedTexture2d],
    first_stage: ShaderStage,
) -> (u128, u128) {
    let mut vs_mask = 0u128;
    let mut fs_mask = 0u128;
    for tex in textures {
        if !tex.normalized_coords && tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            if tex.stage == first_stage {
                vs_mask |= bit;
            } else if tex.stage == ShaderStage::Fragment {
                fs_mask |= bit;
            }
        }
    }
    (vs_mask, fs_mask)
}

pub(super) fn compute_sampled_buffer_tex_masks(
    textures: &[DecodedTexture2d],
    first_stage: ShaderStage,
) -> (u128, u128, u128, u128, u128) {
    let (mut vs, mut tcs, mut tes, mut gs, mut fs) = (0u128, 0u128, 0u128, 0u128, 0u128);
    for tex in textures {
        if tex.is_texel_buffer && tex.target == TexTarget::Color1D && tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            match tex.stage {
                s if s == first_stage => vs |= bit,
                ShaderStage::TessControl => tcs |= bit,
                ShaderStage::TessEval => tes |= bit,
                // A mesh program after a task program takes the geometry slot of the pipeline.
                ShaderStage::Geometry | ShaderStage::Mesh => gs |= bit,
                ShaderStage::Fragment => fs |= bit,
                ShaderStage::Vertex | ShaderStage::Task | ShaderStage::Compute => {}
            }
        }
    }
    (vs, tcs, tes, gs, fs)
}

fn phys_ranges_bounds(ranges: &[(u64, u64)]) -> (u64, u64) {
    let mut min_p = u64::MAX;
    let mut max_p = 0u64;
    for &(s, l) in ranges {
        if l > 0 {
            min_p = min_p.min(s);
            max_p = max_p.max(s.saturating_add(l));
        }
    }
    if min_p < max_p {
        (min_p, max_p)
    } else {
        (0, 0)
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "checks topology-epoch surface absence and dirty-surface overlap separately"
)]
fn fast_static_fp_dirty_ok(
    fs: &mut CachedStaticTexFast,
    first_phys: Option<u64>,
    phys_ranges: Option<&[(u64, u64)]>,
    topology_epoch: u64,
    surfaces_empty: bool,
    no_surface_starting_at: impl FnOnce(u64) -> bool,
    cur_dirty_gen: u64,
    dirty_count: u64,
    overlaps_dirty: impl FnOnce(&[(u64, u64)]) -> bool,
) -> (bool, bool) {
    let was_verified = topology_epoch != 0 && fs.verified_no_surface_topo_epoch == topology_epoch;
    let fp_ok = if surfaces_empty || was_verified {
        true
    } else {
        let none = first_phys.is_some_and(no_surface_starting_at);
        if none && topology_epoch != 0 {
            fs.verified_no_surface_topo_epoch = topology_epoch;
        }
        none
    };
    let dirty_ok = if fp_ok {
        if fs.verified_no_dirty_gen == cur_dirty_gen {
            true
        } else if dirty_count == 0 {
            fs.verified_no_dirty_gen = cur_dirty_gen;
            true
        } else if let Some(pr) = phys_ranges
            && !overlaps_dirty(pr)
        {
            fs.verified_no_dirty_gen = cur_dirty_gen;
            true
        } else {
            false
        }
    } else {
        false
    };
    (fp_ok, dirty_ok)
}

fn fast_static_evict_ok(
    fs_evict_gen: &mut u64,
    cur_evict_gen: u64,
    content_id: u64,
    cache: Option<&TextureDecodeCache>,
) -> bool {
    if *fs_evict_gen == cur_evict_gen {
        return true;
    }
    if content_id == 0 || cache.is_some_and(|c| c.is_uploaded(content_id)) {
        *fs_evict_gen = cur_evict_gen;
        return true;
    }
    false
}

fn revalidate_fast_resident(
    fr: &mut CachedResidentTexFast,
    target: TexTarget,
    topology_epoch: u64,
    land_epoch: u64,
    surfaces: Surfaces<'_, '_>,
    bus: &dyn GpuMemoryBus,
) -> bool {
    if !fr.dirty_on_gpu {
        let cur_armed = bus.armed_invalidation_epoch();
        if fr.armed_invalidation_epoch.is_some() && cur_armed == fr.armed_invalidation_epoch {
            // Clean pages unchanged since last armed invalidation epoch.
        } else if fr.region_epochs.is_valid(bus) {
            if cur_armed.is_some() && !fr.page_stamps.is_empty() {
                fr.armed_invalidation_epoch = cur_armed;
            }
        } else {
            let writes_seen = WritesSeen::now(bus);
            if !fr.page_stamps.is_empty() && bus.validate_gpu_page_epochs(&fr.page_stamps) {
                fr.region_epochs.follow(writes_seen, bus);
                fr.armed_invalidation_epoch = cur_armed;
            } else {
                return false;
            }
        }
    }
    if fr.topology_epoch == topology_epoch && (!fr.dirty_on_gpu || fr.land_epoch == land_epoch) {
        return true;
    }
    if fr.target != target {
        return false;
    }
    let changes_clear = fr
        .seen_changes
        .zip(surfaces.changes())
        .is_some_and(|(seen, changes)| !changes.any_since(seen, fr.phys_bounds));
    let revalidated = if changes_clear {
        true
    } else if fr.topology_epoch == topology_epoch {
        match &fr.source {
            CachedResidentTexFastSource::Single {
                handle,
                image_id,
                surface_key,
                ..
            } => {
                surfaces.get(surface_key).is_some_and(|snap| {
                    snap.image_id == *image_id
                        && (handle.is_none() || snap.handle == *handle)
                        && snap.dirty_on_gpu == fr.dirty_on_gpu
                }) && !surfaces
                    .drawn_on(&surface_key.rows())
                    .any(|other| other.image_id != *image_id)
            }
            CachedResidentTexFastSource::MipChain {
                mips,
                mip_image_ids,
                ..
            } => {
                mips.len() == mip_image_ids.len()
                    && mips.iter().zip(mip_image_ids.iter()).all(|(slice, &id)| {
                        slice.converted.is_none()
                            && surfaces.get(&slice.surface).is_some_and(|snap| {
                                snap.image_id == id
                                    && snap.dirty_on_gpu
                                    && (slice.handle.is_none() || snap.handle == slice.handle)
                            })
                            && !surfaces
                                .drawn_on(&slice.surface.rows())
                                .any(|other| other.image_id != id)
                    })
            }
        }
    } else {
        false
    };
    if revalidated {
        fr.topology_epoch = topology_epoch;
        fr.land_epoch = land_epoch;
        fr.seen_changes = surfaces
            .changes()
            .map(crate::by_address::RecentChanges::now);
    }
    revalidated
}

#[cfg(test)]
mod fast_resident_tests {
    use super::*;
    use crate::maxwell_3d::{MipChainSlice, ResidentSurfaceSnapshot};
    use crate::maxwell_3d_sink::surface_mirror::SurfaceMirror;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::{ResidentSurfaceKey, ResidentSurfaceLayout};

    struct DummyBus;
    impl viberden_gpu_core::maxwell::GpuMemoryReader for DummyBus {
        fn read_gpu(&mut self, _va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }
    impl GpuMemoryBus for DummyBus {
        fn write_gpu(&mut self, _va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
    }

    fn make_snap(id: u64, phys: u64, dirty: bool) -> ResidentSurfaceSnapshot {
        ResidentSurfaceSnapshot {
            handle: None,
            key: ResidentSurfaceKey {
                phys_ranges: Arc::from([(phys, 0x1000)]),
                width: 16,
                height: 16,
                depth: 1,
                array_layers: 1,
                bpp_bytes: 4,
                canonical_format: vk::Format::R8G8B8A8_UNORM,
                layout: ResidentSurfaceLayout::Linear { pitch_bytes: 64 },
                is_depth_stencil: false,
                is_3d: false,
                sample_count: Maxwell3dSampleCount::S1,
                zeta_guest_format: None,
            },
            owned_rows: None,
            image_id: id,
            base_format: vk::Format::R8G8B8A8_UNORM,
            supports_storage: true,
            dirty_on_gpu: dirty,
            region_write_epoch: None,
            page_stamps: super::worker::empty_page_stamps(),
            footprint_bytes: 0x1000,
            last_used_seq: 0,
        }
    }

    #[test]
    fn fast_resident_survives_unrelated_landing_and_invalidates_on_own_landing() {
        let mut mirror = SurfaceMirror::default();
        let tex_snap = make_snap(1, 0x10_000, true);
        let other_snap = make_snap(2, 0x80_000, true);
        mirror.update(vec![tex_snap.clone(), other_snap], &[]);
        let mut fr = CachedResidentTexFast {
            target: TexTarget::Color2D,
            topology_epoch: 10,
            land_epoch: 5,
            seen_changes: Some(mirror.changes().now()),
            phys_bounds: phys_ranges_bounds(&tex_snap.key.phys_ranges),
            dirty_on_gpu: true,
            armed_invalidation_epoch: None,
            region_epochs: RegionEpochs::None,
            page_stamps: super::worker::empty_page_stamps(),
            source: CachedResidentTexFastSource::Single {
                handle: None,
                image_id: 1,
                surface_key: tex_snap.key.clone(),
                copy_extent: None,
            },
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sample_grid: None,
            normalized_coords: true,
            guest_ranges: super::worker::empty_guest_ranges(),
        };

        // Unrelated surface landing bumps land_epoch (and even topology_epoch): fast_resident stays valid.
        mirror.update(vec![make_snap(2, 0x80_000, false)], &[]);
        let list_after_other = mirror.list();
        assert!(revalidate_fast_resident(
            &mut fr,
            TexTarget::Color2D,
            11,
            6,
            mirror.surfaces(&list_after_other),
            &DummyBus,
        ));
        assert_eq!(fr.topology_epoch, 11);
        assert_eq!(fr.land_epoch, 6);

        // Landing the cached surface itself MUST invalidate fast_resident.
        mirror.update(vec![make_snap(1, 0x10_000, false)], &[]);
        let list_after_self = mirror.list();
        assert!(!revalidate_fast_resident(
            &mut fr,
            TexTarget::Color2D,
            11,
            7,
            mirror.surfaces(&list_after_self),
            &DummyBus,
        ));
    }

    #[test]
    fn fast_resident_invalidates_on_mipchain_image_id_change_and_overlapping_dirty_surface() {
        let mut mirror = SurfaceMirror::default();
        let mip0 = make_snap(10, 0x20_000, true);
        let mut overlap = make_snap(11, 0x20_000, false);
        overlap.key.width = 32;
        overlap.key.height = 8;
        mirror.update(vec![mip0.clone(), overlap.clone()], &[]);
        let mut fr_mip = CachedResidentTexFast {
            target: TexTarget::Color2D,
            topology_epoch: 5,
            land_epoch: 1,
            seen_changes: Some(mirror.changes().now()),
            phys_bounds: phys_ranges_bounds(&mip0.key.phys_ranges),
            dirty_on_gpu: true,
            armed_invalidation_epoch: None,
            region_epochs: RegionEpochs::None,
            page_stamps: super::worker::empty_page_stamps(),
            source: CachedResidentTexFastSource::MipChain {
                mips: Arc::from([MipChainSlice {
                    surface: mip0.key.clone(),
                    handle: None,
                    layer: 0,
                    mip: 0,
                    width: 16,
                    height: 16,
                    converted: None,
                }]),
                mip_image_ids: Arc::from([10]),
                mip_levels: 1,
                array_layers: 1,
                cube_compatible: false,
            },
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sample_grid: None,
            normalized_coords: true,
            guest_ranges: super::worker::empty_guest_ranges(),
        };

        // Valid mip-chain with `slice.handle: None` revalidates through the `MipChain` check
        // when `seen_changes` is `None`, `topology_epoch` matches, and `land_epoch` bumps.
        let list_ok = mirror.list();
        fr_mip.seen_changes = None;
        assert!(revalidate_fast_resident(
            &mut fr_mip,
            TexTarget::Color2D,
            5,
            2,
            mirror.surfaces(&list_ok),
            &DummyBus,
        ));
        fr_mip.land_epoch = 1;
        fr_mip.seen_changes = Some(mirror.changes().now());

        // An overlapping surface becoming dirty inside `phys_bounds` invalidates even when
        // `topology_epoch` and the cached slice's own `image_id` are unchanged.
        overlap.dirty_on_gpu = true;
        mirror.update(vec![overlap], &[]);
        let list_overlap = mirror.list();
        assert!(!revalidate_fast_resident(
            &mut fr_mip,
            TexTarget::Color2D,
            5,
            2,
            mirror.surfaces(&list_overlap),
            &DummyBus,
        ));

        // Reset with only `mip0` and replace it with a different `image_id` -> must invalidate.
        let mut mirror2 = SurfaceMirror::default();
        mirror2.update(vec![mip0.clone()], &[]);
        fr_mip.topology_epoch = 8;
        fr_mip.land_epoch = 3;
        fr_mip.seen_changes = Some(mirror2.changes().now());
        mirror2.update(vec![make_snap(99, 0x20_000, true)], &[]);
        let list_replaced = mirror2.list();
        assert!(!revalidate_fast_resident(
            &mut fr_mip,
            TexTarget::Color2D,
            8,
            4,
            mirror2.surfaces(&list_replaced),
            &DummyBus,
        ));
    }

    #[test]
    fn fast_resident_mipchain_handle_match_and_converted_slice() {
        let mip0 = make_snap(10, 0x20_000, true);
        let h1 = viberden_types::ImageHandle::from_raw_parts(1, 1).unwrap();
        let h2 = viberden_types::ImageHandle::from_raw_parts(2, 1).unwrap();
        let mut mip0_h = mip0.clone();
        mip0_h.handle = Some(h1);
        let mut mirror_h = SurfaceMirror::default();
        mirror_h.update(vec![mip0_h], &[]);
        let list_h = mirror_h.list();
        let mut fr_h = CachedResidentTexFast {
            target: TexTarget::Color2D,
            topology_epoch: 1,
            land_epoch: 1,
            seen_changes: None,
            phys_bounds: phys_ranges_bounds(&mip0.key.phys_ranges),
            dirty_on_gpu: true,
            armed_invalidation_epoch: None,
            region_epochs: RegionEpochs::None,
            page_stamps: super::worker::empty_page_stamps(),
            source: CachedResidentTexFastSource::MipChain {
                mips: Arc::from([MipChainSlice {
                    surface: mip0.key.clone(),
                    handle: Some(h1),
                    layer: 0,
                    mip: 0,
                    width: 16,
                    height: 16,
                    converted: None,
                }]),
                mip_image_ids: Arc::from([10]),
                mip_levels: 1,
                array_layers: 1,
                cube_compatible: false,
            },
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sample_grid: None,
            normalized_coords: true,
            guest_ranges: super::worker::empty_guest_ranges(),
        };
        assert!(revalidate_fast_resident(
            &mut fr_h,
            TexTarget::Color2D,
            1,
            2,
            mirror_h.surfaces(&list_h),
            &DummyBus,
        ));
        fr_h.seen_changes = None;
        fr_h.source = CachedResidentTexFastSource::MipChain {
            mips: Arc::from([MipChainSlice {
                surface: mip0.key.clone(),
                handle: Some(h2),
                layer: 0,
                mip: 0,
                width: 16,
                height: 16,
                converted: None,
            }]),
            mip_image_ids: Arc::from([10]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
        };
        assert!(!revalidate_fast_resident(
            &mut fr_h,
            TexTarget::Color2D,
            1,
            3,
            mirror_h.surfaces(&list_h),
            &DummyBus,
        ));

        // A converted mip-chain slice must never validate via `revalidate_fast_resident`.
        let mut mirror3 = SurfaceMirror::default();
        mirror3.update(vec![mip0.clone()], &[]);
        let mut plan_key = mip0.key.clone();
        plan_key.width = 64;
        plan_key.layout = ResidentSurfaceLayout::Linear { pitch_bytes: 256 };
        let plan = crate::surface_bytes::HandOver::plan(&plan_key, &[&plan_key]).unwrap();
        let converted = Arc::new(crate::maxwell_3d::ConvertedLevel {
            plan,
            source_image_ids: vec![10],
            from_memory: Arc::from([]),
            texels: crate::maxwell_3d::LevelTexels::All,
            turing_gob_swap: false,
        });
        let mut fr_conv = CachedResidentTexFast {
            source: CachedResidentTexFastSource::MipChain {
                mips: Arc::from([MipChainSlice {
                    surface: mip0.key,
                    handle: None,
                    layer: 0,
                    mip: 0,
                    width: 16,
                    height: 16,
                    converted: Some(converted),
                }]),
                mip_image_ids: Arc::from([10]),
                mip_levels: 1,
                array_layers: 1,
                cube_compatible: false,
            },
            topology_epoch: 1,
            land_epoch: 1,
            seen_changes: None,
            ..fr_h
        };
        let list3 = mirror3.list();
        assert!(!revalidate_fast_resident(
            &mut fr_conv,
            TexTarget::Color2D,
            1,
            2,
            mirror3.surfaces(&list3),
            &DummyBus,
        ));
    }

    #[test]
    fn is_covered_flags_partial_and_mismatched_drawn_surfaces() {
        let mut words = [0u32; 8];
        words[0] = 0x08
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        words[1] = 0x0002_0000;
        words[2] = 2 << 21; // Pitch
        words[3] = 64 >> 5;
        words[4] = 15; // 16 px wide
        words[5] = 15; // 16 px tall
        let tic = TicDescriptor::decode(words).unwrap();
        let ranges = [(0x20_000_u64, 0x1000_u64)];

        let sink = crate::VkMaxwell3dSink::new(crate::VkMaxwell3dSinkConfig::default());
        let land_handle = sink.land_handle();
        let zero_a = AtomicU64::new(0);
        let zero_b = AtomicU64::new(0);
        let run_case = |snap: ResidentSurfaceSnapshot| -> (bool, usize) {
            let mut mirror = SurfaceMirror::default();
            mirror.update(vec![snap], &[]);
            let list = mirror.list();
            let mut phys_cache = PhysRangeCache::default();
            let mut ctx = ResidentTexLookupCtx {
                written: None,
                surfaces: mirror.surfaces(&list),
                topology_epoch: 0,
                land_epoch: 0,
                active_write_ranges: &[],
                land_handle: &land_handle,
                phys_range_cache: &mut phys_cache,
                out_bindings: Vec::new(),
                out_normalized: Vec::new(),
                out_guest_ranges: Vec::new(),
                as_tex_hits: &zero_a,
                feedback_copies: &zero_b,
                skipped_stale_resident: false,
                any_clean_resident_hit: false,
                converts_with_gob_swap: None,
                completes_from_memory: false,
                through_memory: "",
                out_heap_candidates: Vec::new(),
                out_heap_mip_candidates: Vec::new(),
                out_covered: Vec::new(),
                perf: None,
            };
            let covered = ctx.is_covered(7, &tic, &ranges);
            (covered, ctx.out_covered.len())
        };

        // 1) Matching whole drawn surface -> NOT covered.
        let whole = make_snap(1, 0x20_000, true);
        assert_eq!(run_case(whole.clone()), (false, 0));

        // 2) Mismatched-range whole drawn surface overlapping `ranges` -> covered.
        let mut bigger = whole.clone();
        bigger.key.phys_ranges = Arc::from([(0x20_000, 0x2000)]);
        assert_eq!(run_case(bigger), (true, 1));

        // 3) Matching-range PARTIAL drawn surface -> covered.
        let partial = ResidentSurfaceSnapshot {
            owned_rows: Some(Arc::from([(0x20_800, 0x800)])),
            ..whole
        };
        assert_eq!(run_case(partial), (true, 1));
    }

    #[test]
    fn fast_resident_clean_surface_survives_unrelated_region_bump_via_page_stamps_and_invalidates_on_page_write()
     {
        struct EpochBus {
            armed: u64,
            global: u64,
            region0: u64,
            page_epoch: ContentEpoch,
            page_checks: std::sync::atomic::AtomicU64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for EpochBus {
            fn read_gpu(&mut self, _va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        impl GpuMemoryBus for EpochBus {
            fn write_gpu(&mut self, _va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.region0)
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.page_checks.fetch_add(1, Ordering::Relaxed);
                stamps
                    .iter()
                    .all(|&(idx, ep)| idx == PageIndex::new(0x10) && ep == self.page_epoch)
            }
        }

        let mut mirror = SurfaceMirror::default();
        let mut tex_snap = make_snap(1, 0x10_000, false);
        let stamp = (PageIndex::new(0x10), ContentEpoch::new(3));
        tex_snap.page_stamps = Arc::from([stamp]);
        mirror.update(vec![tex_snap.clone()], &[]);
        let list = mirror.list();
        let bus0 = EpochBus {
            armed: 10,
            global: 20,
            region0: 30,
            page_epoch: ContentEpoch::new(3),
            page_checks: std::sync::atomic::AtomicU64::new(0),
        };
        let mut fr = CachedResidentTexFast {
            target: TexTarget::Color2D,
            topology_epoch: 1,
            land_epoch: 1,
            seen_changes: Some(mirror.changes().now()),
            phys_bounds: phys_ranges_bounds(&tex_snap.key.phys_ranges),
            dirty_on_gpu: false,
            armed_invalidation_epoch: Some(10),
            region_epochs: RegionEpochs::capture(&bus0, &tex_snap.page_stamps),
            page_stamps: Arc::from([stamp]),
            source: CachedResidentTexFastSource::Single {
                handle: None,
                image_id: 1,
                surface_key: tex_snap.key.clone(),
                copy_extent: None,
            },
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sample_grid: None,
            normalized_coords: true,
            guest_ranges: super::worker::empty_guest_ranges(),
        };

        // Unrelated write in same 2 MiB region bumps armed/global/region epochs, but page 0x10
        // keeps ContentEpoch(3) -> must revalidate via page_stamps and refresh cached epochs.
        let mut bus = EpochBus {
            armed: 11,
            global: 21,
            region0: 31,
            page_epoch: ContentEpoch::new(3),
            page_checks: std::sync::atomic::AtomicU64::new(0),
        };
        assert!(revalidate_fast_resident(
            &mut fr,
            TexTarget::Color2D,
            1,
            1,
            mirror.surfaces(&list),
            &bus,
        ));
        assert_eq!(bus.page_checks.load(Ordering::Relaxed), 1);
        assert_eq!(fr.armed_invalidation_epoch, Some(11));

        // Subsequent lookup at the new armed epoch hits O(1) without calling validate_gpu_page_epochs.
        assert!(revalidate_fast_resident(
            &mut fr,
            TexTarget::Color2D,
            1,
            1,
            mirror.surfaces(&list),
            &bus,
        ));
        assert_eq!(bus.page_checks.load(Ordering::Relaxed), 1);

        // Actual write to page 0x10 bumps armed epoch and page ContentEpoch -> must invalidate.
        bus.armed = 12;
        bus.global = 22;
        bus.region0 = 32;
        bus.page_epoch = ContentEpoch::new(4);
        assert!(!revalidate_fast_resident(
            &mut fr,
            TexTarget::Color2D,
            1,
            1,
            mirror.surfaces(&list),
            &bus,
        ));
        assert_eq!(bus.page_checks.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn fast_static_survives_unrelated_texture_eviction_and_invalidates_on_own_eviction() {
        let mut cache = TextureDecodeCache::with_residency_and_gob_swap(
            viberden_policy::GpuResidencyMode::Resident,
            false,
        );
        let k1 =
            crate::maxwell_3d_sink::texture_cache::TextureDecodeCacheKey::from_raw(0x1000, [1; 8]);
        let k2 =
            crate::maxwell_3d_sink::texture_cache::TextureDecodeCacheKey::from_raw(0x2000, [2; 8]);
        let mut d1 = crate::maxwell_3d_sink::tic::TicDecodedData::solid_rgba_for_test(4, 4);
        let mut d2 = crate::maxwell_3d_sink::tic::TicDecodedData::solid_rgba_for_test(4, 4);
        cache.insert_for_test(k1, &mut d1);
        cache.mark_uploaded(d1.content_id);
        let mut fs_gen = cache.eviction_gen;

        // Replace an unrelated texture `k2` twice to bump `cache.eviction_gen`.
        cache.insert_for_test(k2, &mut d2);
        let mut d2b = crate::maxwell_3d_sink::tic::TicDecodedData::solid_rgba_for_test(4, 4);
        cache.insert_for_test(k2, &mut d2b);
        assert_ne!(cache.eviction_gen, fs_gen);

        // `d1.content_id` is still uploaded: `fast_static_evict_ok` keeps it and advances `fs_gen`.
        assert!(fast_static_evict_ok(
            &mut fs_gen,
            cache.eviction_gen,
            d1.content_id,
            Some(&cache)
        ));
        assert_eq!(fs_gen, cache.eviction_gen);

        // Replacing `k1` evicts `d1.content_id`: `fast_static_evict_ok` MUST return `false`.
        let mut d1b = crate::maxwell_3d_sink::tic::TicDecodedData::solid_rgba_for_test(4, 4);
        cache.insert_for_test(k1, &mut d1b);
        assert_ne!(cache.eviction_gen, fs_gen);
        assert!(!fast_static_evict_ok(
            &mut fs_gen,
            cache.eviction_gen,
            d1.content_id,
            Some(&cache)
        ));
    }

    #[test]
    fn fast_static_rechecks_dirty_surfaces_when_only_dirty_gen_advances() {
        use std::sync::Arc;

        use super::{
            CachedStaticTexFast, DecodedTexture2d, PixelFormat, RegionEpochs, ShaderStage,
            TexTarget,
        };
        use crate::resident_surfaces::DirtySurfaceIndex;

        let tex = DecodedTexture2d {
            stage: ShaderStage::Fragment,
            slot: 0,
            width: 4,
            height: 4,
            depth: 1,
            array_layers: 1,
            view_layers: 1,
            mip_levels: 1,
            target: TexTarget::Color2D,
            format: PixelFormat::Rgba8Unorm,
            vk_format: ash::vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            is_texel_buffer: false,
            texel_window: None,
            aspect: ash::vk::ImageAspectFlags::COLOR,
            swizzle: [ash::vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: super::worker::empty_mip_regions(),
            normalized_coords: true,
            sample_grid: None,
            guest_range: None,
            guest_ranges: super::worker::empty_guest_ranges(),
            content_id: 1,
            pixels: Texels::none(),
            astc_gpu_block_dims: None,
            sampler: Maxwell3dSamplerConfig::default(),
        };
        let mut fs = CachedStaticTexFast {
            template: tex,
            target: TexTarget::Color2D,
            eviction_gen: 0,
            verified_no_dirty_gen: 0,
            verified_no_surface_topo_epoch: 0,
            armed_invalidation_epoch: None,
            region_epochs: RegionEpochs::None,
            page_stamps: super::worker::empty_page_stamps(),
        };
        let dirty = DirtySurfaceIndex::default();
        let phys_ranges = [(0x10_0000_u64, 0x1000_u64)];

        // Initial check at topology_epoch = 7 caches `verified_no_surface_topo_epoch = 7`
        // and `verified_no_dirty_gen = dirty.generation()`.
        let (fp0, dirty0) = fast_static_fp_dirty_ok(
            &mut fs,
            Some(0x10_0000),
            Some(&phys_ranges),
            7,
            false,
            |_| true,
            dirty.generation(),
            dirty.count(),
            |pr| dirty.overlaps(pr),
        );
        assert!(fp0 && dirty0);
        assert_eq!(fs.verified_no_surface_topo_epoch, 7);

        // Draw into an already-existing resident surface overlapping `0x10_0000..0x10_1000`:
        // `topology_epoch` stays 7, while `dirty.generation()` advances.
        dirty.pre_mark(1, Arc::from(phys_ranges));
        let mut topo_called = false;
        let (fp1, dirty1) = fast_static_fp_dirty_ok(
            &mut fs,
            Some(0x10_0000),
            Some(&phys_ranges),
            7,
            false,
            |_| {
                topo_called = true;
                true
            },
            dirty.generation(),
            dirty.count(),
            |pr| dirty.overlaps(pr),
        );
        assert!(
            !topo_called,
            "fp_ok must stay memoized on unchanged topology_epoch"
        );
        assert!(fp1);
        assert!(
            !dirty1,
            "dirty_ok must reject when dirty_surface_generation advances over overlap"
        );
    }
}
