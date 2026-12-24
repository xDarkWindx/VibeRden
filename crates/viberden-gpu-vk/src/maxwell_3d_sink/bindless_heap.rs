//! Bindless descriptor heap contents and their revalidation.

use std::sync::atomic::Ordering;
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDescriptorPool};
use viberden_hw_spec::maxwell::{
    MsaaMode, TextureType, TicDescriptor, TicHeaderVersion, TscDescriptor,
};
use viberden_shader::{ShaderStage, TexTarget};
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, ImageHandle, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT,
};

use super::ranges::{
    PhysRangeCache, PhysRangeList, effective_mapping_epochs, page_stamps_overlap_phys,
    phys_len_ranges_overlap_end_ranges, region_idx_overlaps_phys, va_range_overlaps_any,
};
use super::resident_textures::{TextureLevel, starts_with, try_resolve_resident_tex_binding};
use super::texture_cache::{
    ArmedRegionEpochs, DrawScratchBuffers, RegionEpochs, TextureDecodeCache, TextureDecodeCacheKey,
    read_armed_region_epoch,
};
use super::textures::{
    ResidentTexLookupCtx, is_sint_vk_format, is_uint_vk_format, resolve_tic_texture,
    tic_dirty_overlap_phys_ranges,
};
use super::tic::{
    DESCRIPTOR_BYTES, DecodedTexture2d, TicDecodedData, build_sampler_from_tsc,
    compute_block_linear_mip_layout_stack, compute_tic_cache_footprint, map_tic_texture_type,
    read_from_snapshot, read_tic_texture_data_with_gob_swap, read_tic_texture_data_with_reader_ex,
    retarget_decoded_texture, sampled_levels, tic_format_info, tic_host_swizzle,
    tic_is_stencil_sampling,
};

use super::worker::{ActiveSessionKey, WorkerMsg, empty_bytes_arc};
use crate::maxwell_3d::{
    MipChainSlice, ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource,
    map_tic_format_to_vk,
};

use crate::maxwell_3d_state::{Maxwell3dSamplerConfig, Maxwell3dTextureUpload};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey, join_phys_ranges, ranges_overlap};

/// Heap slot, guest range, region epoch and page stamps of a texture under watch.
type WatchedHeapRange = (
    u32,
    GpuVAddr,
    ByteLen,
    u64,
    Arc<[(PageIndex, ContentEpoch)]>,
);

pub(super) struct CachedHeapCandidateSlot {
    pub(super) slot: u32,
    pub(super) tic: TicDescriptor,
    pub(super) footprint: u64,
    pub(super) vk_format: vk::Format,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) phys_ranges: PhysRangeList,
}

pub(super) struct CachedHeapMipChainCandidate {
    pub(super) slot: u32,
    first_slice_va: GpuVAddr,
    first_slice_footprint: u64,
    pub(super) first_slice_phys: Option<u64>,
}

pub(super) fn try_build_heap_mip_chain_candidate(
    slot: u32,
    target: TexTarget,
    tic: &TicDescriptor,
    phys_range_cache: &mut PhysRangeCache,
    bus: &mut dyn GpuMemoryBus,
) -> Option<CachedHeapMipChainCandidate> {
    if tic.header_version != TicHeaderVersion::BlockLinear
        || tic.msaa_mode != MsaaMode::Msaa1x1
        || tic_is_stencil_sampling(tic)
    {
        return None;
    }
    let eff_max_mip = u8::try_from(sampled_levels(tic).1).ok()?;
    if tic.res_min_mip_level > eff_max_mip || eff_max_mip > tic.max_mip_level || eff_max_mip > 12 {
        return None;
    }
    let is_cube = target == TexTarget::ColorCube && tic.texture_type == TextureType::TextureCubemap;
    let is_array_assemble = target == TexTarget::ColorArray2D
        && tic.texture_type == TextureType::Texture2DArray
        && tic.depth > 1
        && tic.depth <= 64;
    let is_mip_2d = target == TexTarget::Color2D
        && matches!(
            tic.texture_type,
            TextureType::Texture2D | TextureType::Texture2DNoMipmap
        )
        && (tic.res_min_mip_level != 0 || eff_max_mip != 0);
    if !(is_cube || is_array_assemble || is_mip_2d) {
        return None;
    }
    let fmt_info = tic_format_info(tic.format)?;
    // Resident GPU render targets and storage images are always uncompressed (1x1 block).
    if fmt_info.block_w != 1 || fmt_info.block_h != 1 {
        return None;
    }
    if map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).is_err() {
        return None;
    }
    let total_mips = u32::from(tic.max_mip_level).saturating_add(1);
    let (mip_layouts_arr, mip_count, _) = compute_block_linear_mip_layout_stack(
        tic.width,
        tic.height,
        1,
        1,
        1,
        fmt_info.bytes_per_block,
        tic.block_size_log2[1],
        tic.block_size_log2[2],
        tic.tile_width_in_gobs,
        false,
        false,
        total_mips,
    )
    .ok()?;
    let mip = *mip_layouts_arr
        .get(..mip_count)
        .and_then(|s| s.get(usize::from(tic.res_min_mip_level)))?;
    let first_slice_va = GpuVAddr::new(tic.address.get().checked_add(mip.offset)?);
    let first_slice_phys = phys_range_cache
        .resolve(first_slice_va, ByteLen::new(mip.footprint), bus)
        .ok()
        .and_then(|pr| pr.first().map(|&(p, _)| p));
    Some(CachedHeapMipChainCandidate {
        slot,
        first_slice_va,
        first_slice_footprint: mip.footprint,
        first_slice_phys,
    })
}

/// Content of the bindless texture heap for one draw (Vibeden `SyncBindlessTextureHeap`): every
/// populated TIC of the bound pool, by index, and every TSC. Slots left out read zero.
#[derive(Debug, Default)]
pub(crate) struct BindlessHeapFetch {
    /// Decoded textures; `slot` is the TIC index.
    pub(crate) textures: Vec<DecodedTexture2d>,
    /// Resident render targets sampled through the heap; `slot` is the TIC index.
    pub(crate) resident: Vec<ResidentTexBinding>,
    /// Samplers by TSC index (the TIC index when samplers are linked).
    pub(crate) samplers: Vec<(u32, Maxwell3dSamplerConfig)>,
    /// Populated TICs left null (unsupported format, integer view, decode error, uncacheable).
    pub(crate) skipped: u64,
    /// Raw TIC words captured during the full heap walk for incremental diff patching.
    pub(crate) tic_words: Vec<[u32; 8]>,
    /// Raw TSC words captured during the full heap walk for incremental diff patching.
    pub(crate) tsc_words: Vec<[u32; 8]>,
    /// TIC indices cleared back to null during an incremental patch (`resident_only == true`).
    pub(crate) cleared_tics: Vec<u32>,
    /// When true, only `resident` / changed `textures` / `cleared_tics` / `samplers` are patched
    /// on the existing heap.
    pub(crate) resident_only: bool,
    /// TIC slot indices whose backing GPU VA returned `UnmappedGpuVa` during this heap walk,
    /// tracked individually so pure-map updates probe only those slots instead of disabling
    /// incremental invalidation for all already-mapped watched textures.
    pub(crate) unmapped_tic_slots: Vec<u32>,
}

/// Upload views of the heap's decoded textures, keyed by TIC index.
pub(super) fn heap_texture_uploads(
    heap: Option<&BindlessHeapFetch>,
) -> Vec<(u32, Maxwell3dTextureUpload<'_>, u64)> {
    heap.map_or_else(Vec::new, |h| {
        h.textures
            .iter()
            .map(|tex| {
                (
                    tex.slot,
                    Maxwell3dTextureUpload {
                        vk_format: tex.vk_format,
                        is_bc: tex.is_bc,
                        aspect: tex.aspect,
                        target: tex.target,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        mip_levels: tex.mip_levels,
                        swizzle: tex.swizzle,
                        mip_regions: tex.mip_regions.clone(),
                        data: &tex.pixels,
                        astc_gpu_block_dims: tex.astc_gpu_block_dims,
                        sampler: tex.sampler,
                        is_texel_buffer: false,
                    },
                    tex.content_id,
                )
            })
            .collect()
    })
}

/// Reads `count` 32-byte descriptors of `pool` into reusable byte buffer `raw`, zero-filling
/// unmapped pages (the hardware reads an unmapped descriptor as zero, which is a null
/// header/sampler).
fn read_descriptor_pool_into(
    pool: Maxwell3dDescriptorPool,
    count: u32,
    bus: &mut dyn GpuMemoryBus,
    raw: &mut Vec<u8>,
) -> Result<usize, GpuExecError> {
    let len = usize::try_from(u64::from(count).saturating_mul(DESCRIPTOR_BYTES))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_descriptor_oob"))?;
    if raw.len() < len {
        raw.resize(len, 0);
    }
    if let Some(dst) = raw.get_mut(..len) {
        bus.read_gpu_zero_unmapped(pool.address, dst)?;
    }
    Ok(len)
}

fn words_to_le_bytes(words: &[[u32; 8]], out: &mut Vec<u8>) {
    let total = words.len().saturating_mul(32);
    out.clear();
    out.reserve(total);
    for w in words {
        for &word in w {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
}

fn decode_pool_words_from_bytes(raw: &[u8]) -> Vec<[u32; 8]> {
    raw.as_chunks::<32>()
        .0
        .iter()
        .map(|d| {
            let mut words = [0u32; 8];
            for (dst, chunk) in words.iter_mut().zip(d.as_chunks::<4>().0) {
                *dst = u32::from_le_bytes(*chunk);
            }
            words
        })
        .collect()
}

/// Reads `count` 32-byte descriptors of `pool`, zero-filling unmapped pages (the hardware reads
/// an unmapped descriptor as zero, which is a null header/sampler).
fn read_descriptor_pool(
    pool: Maxwell3dDescriptorPool,
    count: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<[u32; 8]>, GpuExecError> {
    let mut raw = Vec::new();
    let len = read_descriptor_pool_into(pool, count, bus, &mut raw)?;
    Ok(decode_pool_words_from_bytes(raw.get(..len).unwrap_or(&[])))
}

/// Whether a TIC can be viewed through the heap (Vibeden `IsBindlessHeapCandidate`): a sampled,
/// single-sample texture with an address and non-zero extent. Buffers and MSAA are not in the heap.
pub(super) fn heap_tic_target(tic: &TicDescriptor) -> Option<TexTarget> {
    if tic.address.get() == 0
        || tic.width == 0
        || tic.height == 0
        || tic.msaa_mode != MsaaMode::Msaa1x1
        || tic.texture_type == TextureType::Texture1DBuffer
        || tic.header_version == TicHeaderVersion::OneDBuffer
        || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
    {
        return None;
    }
    // Shaders declare every texture of the heap as float, and a view of another kind cannot stand
    // there. Reading such a texture would only cost its way from the GPU to guest memory.
    if tic_is_stencil_sampling(tic)
        || map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb)
            .is_ok_and(|format| is_uint_vk_format(format) || is_sint_vk_format(format))
    {
        return None;
    }
    let target = map_tic_texture_type(tic.texture_type);
    target.heap_binding().map(|_| target)
}

pub(super) struct PendingBatchTexDecode {
    pub(super) key: TextureDecodeCacheKey,
    pub(super) seq: u64,
    pub(super) tic: TicDescriptor,
    pub(super) footprint: u64,
    pub(super) content_hash: (u64, u64),
    pub(super) raw_guest: Vec<u8>,
    pub(super) armed_epoch: Option<u64>,
    pub(super) armed_gmmu_gen: Option<u64>,
    pub(super) armed_host_epoch: Option<u64>,
    pub(super) armed_region_epochs: RegionEpochs,
    pub(super) armed_stamps: Vec<(PageIndex, ContentEpoch)>,
    pub(super) prev_invalidation_count: u32,
    pub(super) is_volatile: bool,
}

pub(super) enum BatchTexPrepare {
    Hit(TicDecodedData),
    Pending(PendingBatchTexDecode),
    Uncacheable,
}

pub(super) struct PendingHeapTexItem {
    pub(super) slot: u32,
    pub(super) target: TexTarget,
    pub(super) pending: PendingBatchTexDecode,
}

pub(super) fn finalize_heap_decoded_tex(
    slot: u32,
    target: TexTarget,
    tic: &TicDescriptor,
    decoded: TicDecodedData,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Option<DecodedTexture2d>, GpuExecError> {
    let decoded =
        if decoded.content_id != 0 && decoded.pixels.is_empty() && decoded.target != target {
            let mut fresh = read_tic_texture_data_with_gob_swap(tic, turing_gob_swap, bus)?;
            fresh.content_id = 0;
            fresh
        } else {
            decoded
        };
    let Some(decoded) = retarget_decoded_texture(decoded, target) else {
        return Ok(None);
    };
    let guest_range = decoded.guest_ranges.first().copied().or_else(|| {
        viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(decoded.guest_footprint))
            .ok()
    });
    Ok(Some(DecodedTexture2d {
        stage: ShaderStage::Fragment,
        slot,
        width: decoded.width,
        height: decoded.height,
        depth: decoded.depth,
        array_layers: decoded.array_layers,
        mip_levels: decoded.mip_levels,
        target: decoded.target,
        format: PixelFormat::Rgba8Unorm,
        vk_format: decoded.vk_format,
        is_bc: decoded.is_bc,
        is_texel_buffer: decoded.is_texel_buffer,
        aspect: decoded.aspect,
        swizzle: decoded.swizzle,
        mip_regions: decoded.mip_regions,
        normalized_coords: tic.normalized_coords,
        sample_grid: None,
        guest_range,
        guest_ranges: decoded.guest_ranges,
        content_id: decoded.content_id,
        pixels: decoded.pixels,
        astc_gpu_block_dims: decoded.astc_gpu_block_dims,
        sampler: Maxwell3dSamplerConfig::default(),
    }))
}

/// Decodes a batch of snapshotted heap textures across CPU cores in parallel (deswizzle + all
/// mip levels + ASTC-to-BC3), sorted largest-first to avoid straggler tails, then commits every
/// decoded texture into `cache` in original slot order.
pub(super) fn flush_heap_decode_batch(
    batch: &mut Vec<PendingHeapTexItem>,
    batch_raw_bytes: &mut usize,
    turing_gob_swap: bool,
    cache: &mut TextureDecodeCache,
    bus: &mut dyn GpuMemoryBus,
    mut on_tex: impl FnMut(u32, Result<Option<DecodedTexture2d>, GpuExecError>),
) {
    if batch.is_empty() {
        *batch_raw_bytes = 0;
        return;
    }
    let items = std::mem::take(batch);
    *batch_raw_bytes = 0;
    let recompress_bc3 = cache.should_recompress_astc_bc3();
    let gpu_astc = cache.should_gpu_decode_astc();
    let decoded_results: Vec<Result<TicDecodedData, GpuExecError>> = if items.len() == 1 {
        items
            .iter()
            .map(|item| {
                let base = item.pending.tic.address.get();
                let raw = item.pending.raw_guest.as_slice();
                read_tic_texture_data_with_reader_ex(
                    &item.pending.tic,
                    turing_gob_swap,
                    recompress_bc3,
                    gpu_astc,
                    true,
                    &mut |va, dst| read_from_snapshot(base, raw, va, dst),
                )
            })
            .collect()
    } else {
        // Schedule largest textures first so 2048x2048 surfaces never trail at the end of a batch.
        let mut work_order: Vec<usize> = (0..items.len()).collect();
        work_order.sort_unstable_by(|&a, &b| {
            let la = items.get(a).map_or(0, |x| x.pending.raw_guest.len());
            let lb = items.get(b).map_or(0, |x| x.pending.raw_guest.len());
            lb.cmp(&la)
        });
        let num_workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, 12)
            .min(items.len());
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<Result<TicDecodedData, GpuExecError>>>> =
            (0..items.len()).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..num_workers {
                scope.spawn(|| {
                    loop {
                        let order_idx = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(&item_idx) = work_order.get(order_idx) else {
                            break;
                        };
                        let Some(item) = items.get(item_idx) else {
                            break;
                        };
                        let base = item.pending.tic.address.get();
                        let raw = item.pending.raw_guest.as_slice();
                        let res = read_tic_texture_data_with_reader_ex(
                            &item.pending.tic,
                            turing_gob_swap,
                            recompress_bc3,
                            gpu_astc,
                            false,
                            &mut |va, dst| read_from_snapshot(base, raw, va, dst),
                        );
                        if let Some(slot) = slots.get(item_idx)
                            && let Ok(mut guard) = slot.lock()
                        {
                            *guard = Some(res);
                        }
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .ok()
                    .flatten()
                    .unwrap_or(Err(GpuExecError::InvalidSurface(
                        "heap_batch_decode_missing",
                    )))
            })
            .collect()
    };
    for (item, dec_res) in items.into_iter().zip(decoded_results) {
        let tic = item.pending.tic;
        let slot = item.slot;
        let target = item.target;
        match dec_res {
            Ok(decoded) => {
                let committed = cache.commit_batch_decode(item.pending, decoded);
                let finalized =
                    finalize_heap_decoded_tex(slot, target, &tic, committed, turing_gob_swap, bus);
                on_tex(slot, finalized);
            }
            Err(err) => on_tex(slot, Err(err)),
        }
    }
}

/// Builds the bindless heap content from the draw's TIC/TSC pools. Per-slot failures leave the
/// slot null and count it: the hardware only faults on a slot the shader actually reads.
#[expect(
    clippy::too_many_arguments,
    reason = "resolves TIC/TSC bindless pools with optional streaming preload to Vulkan worker"
)]
#[expect(
    clippy::too_many_lines,
    reason = "walks the descriptor pool once and classifies each entry"
)]
pub(super) fn fetch_bindless_heap(
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    via_header_index: bool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    mut cache: Option<&mut TextureDecodeCache>,
    mut scratch: Option<&mut DrawScratchBuffers>,
    mut resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    preload_target: Option<(&SyncSender<WorkerMsg>, &ActiveSessionKey)>,
) -> Result<BindlessHeapFetch, GpuExecError> {
    const PRELOAD_BATCH_COUNT: usize = 64;
    const PRELOAD_BATCH_BYTES: usize = 48 * 1024 * 1024;
    const DECODE_BATCH_COUNT: usize = 64;
    const DECODE_BATCH_RAW_BYTES: usize = 32 * 1024 * 1024;
    let mut out = BindlessHeapFetch::default();
    let resident_base = resident_ctx.as_deref().map_or(0, |r| r.out_bindings.len());
    if preload_target.is_some()
        && let Some(c) = cache.as_deref_mut()
    {
        c.clear_pinned_content_ids();
    }
    let mut preload_batch: Vec<DecodedTexture2d> = Vec::new();
    let mut preload_bytes: usize = 0;
    let mut clear_heap_on_first_preload = preload_target.is_some();
    let mut decode_batch: Vec<PendingHeapTexItem> = Vec::new();
    let mut decode_batch_raw_bytes: usize = 0;
    let accept_heap_tex = |slot: u32,
                           resolved: Result<Option<DecodedTexture2d>, GpuExecError>,
                           out: &mut BindlessHeapFetch,
                           cache: &mut Option<&mut TextureDecodeCache>,
                           preload_batch: &mut Vec<DecodedTexture2d>,
                           preload_bytes: &mut usize,
                           clear_heap_on_first_preload: &mut bool| {
        match resolved {
            Ok(Some(tex))
                if tex.content_id != 0
                    && !is_uint_vk_format(tex.vk_format)
                    && !is_sint_vk_format(tex.vk_format) =>
            {
                if let Some(c) = cache.as_deref_mut() {
                    c.pin_content_id(tex.content_id);
                }
                if let Some((tx, target_key)) = preload_target
                    && !tex.pixels.is_empty()
                {
                    *preload_bytes = preload_bytes.saturating_add(tex.pixels.len());
                    preload_batch.push(tex.clone());
                    if preload_batch.len() >= PRELOAD_BATCH_COUNT
                        || *preload_bytes >= PRELOAD_BATCH_BYTES
                    {
                        let uploaded: Vec<(u64, TexTarget)> = preload_batch
                            .iter()
                            .map(|t| (t.content_id, t.target))
                            .collect();
                        let evict_content_ids = cache
                            .as_deref_mut()
                            .map_or_else(Vec::new, TextureDecodeCache::take_pending_evictions);
                        let clear_heap = *clear_heap_on_first_preload;
                        *clear_heap_on_first_preload = false;
                        if tx
                            .send(WorkerMsg::PreloadTexturesAsync {
                                target: *target_key,
                                textures: std::mem::take(preload_batch),
                                evict_content_ids,
                                clear_heap_bindings: clear_heap,
                            })
                            .is_ok()
                            && let Some(c) = cache.as_deref_mut()
                        {
                            for (cid, tgt) in uploaded {
                                c.mark_uploaded(cid, tgt);
                            }
                        }
                        *preload_bytes = 0;
                    }
                    let mut slim = tex;
                    slim.pixels = empty_bytes_arc();
                    out.textures.push(slim);
                } else {
                    out.textures.push(tex);
                }
            }
            Ok(None) => {}
            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                out.unmapped_tic_slots.push(slot);
                out.skipped = out.skipped.saturating_add(1);
            }
            Ok(Some(_)) | Err(_) => out.skipped = out.skipped.saturating_add(1),
        }
    };
    if header_pool.address.get() != 0 {
        let count = header_pool
            .limit
            .saturating_add(1)
            .min(viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT);
        let headers = read_descriptor_pool(header_pool, count, bus)?;
        out.tic_words.clone_from(&headers);
        for (index, words) in (0u32..).zip(headers) {
            if TicDescriptor::is_null_header(&words) {
                continue;
            }
            let Ok(decoded_tic) = TicDescriptor::decode(words) else {
                out.skipped = out.skipped.saturating_add(1);
                continue;
            };
            let Some(target) = heap_tic_target(&decoded_tic) else {
                out.skipped = out.skipped.saturating_add(1);
                continue;
            };
            if let Some(res_ctx) = resident_ctx.as_deref_mut()
                && matches!(target, TexTarget::Color2D | TexTarget::ColorArray2D)
                && matches!(
                    decoded_tic.texture_type,
                    TextureType::Texture2D
                        | TextureType::Texture2DNoMipmap
                        | TextureType::Texture2DArray
                )
                && decoded_tic.msaa_mode == MsaaMode::Msaa1x1
                && decoded_tic.res_min_mip_level == 0
                && decoded_tic.max_mip_level == 0
                && decoded_tic.depth == 1
                && let Some(footprint) = compute_tic_cache_footprint(&decoded_tic)
                && let Ok(vk_format) = map_tic_format_to_vk(
                    decoded_tic.format,
                    decoded_tic.component_types,
                    decoded_tic.srgb,
                )
                && !tic_is_stencil_sampling(&decoded_tic)
                && let Ok(phys_ranges) = res_ctx.phys_range_cache.resolve(
                    decoded_tic.address,
                    ByteLen::new(footprint),
                    bus,
                )
                && !phys_ranges.is_empty()
            {
                let swizzle = tic_host_swizzle(&decoded_tic);
                let view_type = match target {
                    TexTarget::Color2D => vk::ImageViewType::TYPE_2D,
                    _ => vk::ImageViewType::TYPE_2D_ARRAY,
                };
                res_ctx.out_heap_candidates.push(CachedHeapCandidateSlot {
                    slot: index,
                    tic: decoded_tic,
                    footprint,
                    vk_format,
                    swizzle,
                    view_type,
                    phys_ranges,
                });
            }
            if let Some(res_ctx) = resident_ctx.as_deref_mut()
                && let Some(mc_cand) = try_build_heap_mip_chain_candidate(
                    index,
                    target,
                    &decoded_tic,
                    res_ctx.phys_range_cache,
                    bus,
                )
            {
                res_ctx.out_heap_mip_candidates.push(mc_cand);
            }
            if cache.is_some() {
                // Parallel batch-decode path: resolve resident/dirty checks sequentially, then
                // enqueue cacheable misses so 12 threads deswizzle + decode + BC3-encode full
                // textures in parallel with zero intra-mip barrier overhead.
                let pre_resolved_phys = if let Some(res_ctx) = resident_ctx.as_deref_mut() {
                    match try_resolve_resident_tex_binding(
                        &decoded_tic,
                        ShaderStage::Fragment,
                        index,
                        target,
                        Maxwell3dSamplerConfig::default(),
                        true,
                        res_ctx,
                        bus,
                    ) {
                        Ok((true, _)) => continue,
                        Ok((false, phys)) => phys,
                        Err(GpuExecError::UnmappedGpuVa { .. }) => {
                            out.unmapped_tic_slots.push(index);
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                        Err(_) => {
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                    }
                } else {
                    None
                };
                let overlaps_dirty_resident = if let Some(overlap_phys) =
                    tic_dirty_overlap_phys_ranges(
                        &decoded_tic,
                        pre_resolved_phys.as_deref(),
                        resident_ctx.as_deref_mut(),
                        bus,
                    ) {
                    if !overlap_phys.is_empty()
                        && let Some(res_ctx) = resident_ctx.as_deref()
                    {
                        let is_mismatched_transient_alias = res_ctx.snapshots.iter().any(|s| {
                            s.dirty_on_gpu
                                && ranges_overlap(&s.key.phys_ranges, &overlap_phys)
                                && s.key.phys_ranges.as_ref() != overlap_phys.as_slice()
                        });
                        if is_mismatched_transient_alias {
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                        if let Ok(landed) = res_ctx
                            .land_handle
                            .land_overlapping_phys_ranges(&overlap_phys, bus)
                        {
                            if landed > 0 {
                                res_ctx.land_handle.count_texture_landing(
                                    &decoded_tic,
                                    res_ctx,
                                    &overlap_phys,
                                );
                            }
                        } else {
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                    }
                    true
                } else {
                    false
                };
                let prep_res = if let Some(c) = cache.as_deref_mut() {
                    c.prepare_batch_decode(&decoded_tic, words, bus, overlaps_dirty_resident)
                } else {
                    Ok(BatchTexPrepare::Uncacheable)
                };
                match prep_res {
                    Ok(BatchTexPrepare::Hit(decoded)) => {
                        let finalized = finalize_heap_decoded_tex(
                            index,
                            target,
                            &decoded_tic,
                            decoded,
                            turing_gob_swap,
                            bus,
                        );
                        accept_heap_tex(
                            index,
                            finalized,
                            &mut out,
                            &mut cache,
                            &mut preload_batch,
                            &mut preload_bytes,
                            &mut clear_heap_on_first_preload,
                        );
                    }
                    Ok(BatchTexPrepare::Pending(pending)) => {
                        decode_batch_raw_bytes =
                            decode_batch_raw_bytes.saturating_add(pending.raw_guest.len());
                        decode_batch.push(PendingHeapTexItem {
                            slot: index,
                            target,
                            pending,
                        });
                        if decode_batch.len() >= DECODE_BATCH_COUNT
                            || decode_batch_raw_bytes >= DECODE_BATCH_RAW_BYTES
                        {
                            let mut finished: Vec<(
                                u32,
                                Result<Option<DecodedTexture2d>, GpuExecError>,
                            )> = Vec::with_capacity(decode_batch.len());
                            if let Some(c) = cache.as_deref_mut() {
                                flush_heap_decode_batch(
                                    &mut decode_batch,
                                    &mut decode_batch_raw_bytes,
                                    turing_gob_swap,
                                    c,
                                    bus,
                                    |slot, res| finished.push((slot, res)),
                                );
                            }
                            for (slot, res) in finished {
                                accept_heap_tex(
                                    slot,
                                    res,
                                    &mut out,
                                    &mut cache,
                                    &mut preload_batch,
                                    &mut preload_bytes,
                                    &mut clear_heap_on_first_preload,
                                );
                            }
                        }
                    }
                    Ok(BatchTexPrepare::Uncacheable) => {
                        let resolved = resolve_tic_texture(
                            ShaderStage::Fragment,
                            index,
                            target,
                            false,
                            index,
                            header_pool,
                            index,
                            Some(words),
                            Maxwell3dSamplerConfig::default(),
                            turing_gob_swap,
                            true,
                            bus,
                            cache.as_deref_mut(),
                            None,
                            scratch.as_deref_mut(),
                            resident_ctx.as_deref_mut(),
                            None,
                        );
                        accept_heap_tex(
                            index,
                            resolved,
                            &mut out,
                            &mut cache,
                            &mut preload_batch,
                            &mut preload_bytes,
                            &mut clear_heap_on_first_preload,
                        );
                    }
                    Err(err) => {
                        accept_heap_tex(
                            index,
                            Err(err),
                            &mut out,
                            &mut cache,
                            &mut preload_batch,
                            &mut preload_bytes,
                            &mut clear_heap_on_first_preload,
                        );
                    }
                }
                continue;
            }
            let resolved = resolve_tic_texture(
                ShaderStage::Fragment,
                index,
                target,
                false,
                index,
                header_pool,
                index,
                Some(words),
                Maxwell3dSamplerConfig::default(),
                turing_gob_swap,
                true,
                bus,
                cache.as_deref_mut(),
                None,
                scratch.as_deref_mut(),
                resident_ctx.as_deref_mut(),
                None,
            );
            accept_heap_tex(
                index,
                resolved,
                &mut out,
                &mut cache,
                &mut preload_batch,
                &mut preload_bytes,
                &mut clear_heap_on_first_preload,
            );
        }
        if !decode_batch.is_empty() {
            let mut finished: Vec<(u32, Result<Option<DecodedTexture2d>, GpuExecError>)> =
                Vec::with_capacity(decode_batch.len());
            if let Some(c) = cache.as_deref_mut() {
                flush_heap_decode_batch(
                    &mut decode_batch,
                    &mut decode_batch_raw_bytes,
                    turing_gob_swap,
                    c,
                    bus,
                    |slot, res| finished.push((slot, res)),
                );
            }
            for (slot, res) in finished {
                accept_heap_tex(
                    slot,
                    res,
                    &mut out,
                    &mut cache,
                    &mut preload_batch,
                    &mut preload_bytes,
                    &mut clear_heap_on_first_preload,
                );
            }
        }
        if !preload_batch.is_empty()
            && let Some((tx, target_key)) = preload_target
        {
            let uploaded: Vec<(u64, TexTarget)> = preload_batch
                .iter()
                .map(|t| (t.content_id, t.target))
                .collect();
            let evict_content_ids = cache
                .as_deref_mut()
                .map_or_else(Vec::new, TextureDecodeCache::take_pending_evictions);
            let clear_heap = clear_heap_on_first_preload;
            if tx
                .send(WorkerMsg::PreloadTexturesAsync {
                    target: *target_key,
                    textures: std::mem::take(&mut preload_batch),
                    evict_content_ids,
                    clear_heap_bindings: clear_heap,
                })
                .is_ok()
                && let Some(c) = cache
            {
                for (cid, tgt) in uploaded {
                    c.mark_uploaded(cid, tgt);
                }
            }
        }
    }
    if let Some(res_ctx) = resident_ctx {
        out.resident = res_ctx
            .out_bindings
            .split_off(resident_base)
            .into_iter()
            .map(|(binding, _)| binding)
            .collect();
    }
    let sampler_limit = if via_header_index {
        header_pool.limit
    } else {
        sampler_pool.limit
    };
    if sampler_pool.address.get() != 0 {
        let count = sampler_limit
            .saturating_add(1)
            .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT);
        let samplers = read_descriptor_pool(sampler_pool, count, bus)?;
        out.tsc_words.clone_from(&samplers);
        for (index, words) in (0u32..).zip(samplers) {
            if words == [0u32; 8] {
                continue;
            }
            if let Some(cfg) = TscDescriptor::decode(words)
                .ok()
                .and_then(|tsc| build_sampler_from_tsc(&tsc).ok())
            {
                out.samplers.push((index, cfg));
            }
        }
    }
    Ok(out)
}

pub(super) struct CachedHeapResidentSlot {
    pub(super) slot: u32,
    pub(super) handle: Option<ImageHandle>,
    pub(super) surface_key: ResidentSurfaceKey,
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) sampler: Maxwell3dSamplerConfig,
    pub(super) copy_extent: Option<(u32, u32)>,
    /// True when `copy_extent.is_some()` and the underlying resident surface has been written
    /// since the last `FeedbackCopy` sync to the worker (`feedback_barrier=general`).
    pub(super) crop_dirty: bool,
}

pub(super) struct CachedHeapMipChainSlot {
    pub(super) slot: u32,
    pub(super) mips: Arc<[MipChainSlice]>,
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) cube_compatible: bool,
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) sampler: Maxwell3dSamplerConfig,
    /// True when any backing slice surface was written since the last `MipChainAssemble` sync.
    pub(super) dirty: bool,
}

impl CachedHeapMipChainSlot {
    fn to_binding(&self) -> ResidentTexBinding {
        ResidentTexBinding {
            stage: ShaderStage::Fragment,
            slot: self.slot,
            sampler: self.sampler,
            source: ResidentTexSource::MipChainAssemble {
                mips: self.mips.clone(),
                guest_levels: Arc::default(),
                mip_levels: self.mip_levels,
                array_layers: self.array_layers,
                cube_compatible: self.cube_compatible,
                vk_format: self.vk_format,
                aspect: self.aspect,
                swizzle: self.swizzle,
            },
            view_type: self.view_type,
            sample_grid: None,
        }
    }
}

pub(super) enum HeapMissReason {
    MirrorTopo,
    MirrorClean,
    TicTsc,
    Watch,
    Other,
}

pub(super) struct HeapIncrementalPatch {
    pub(super) changed_tics: Vec<(u32, [u32; 8])>,
    pub(super) changed_tscs: Vec<(u32, [u32; 8])>,
    pub(super) new_tic_words: Option<Vec<[u32; 8]>>,
    pub(super) new_tsc_words: Option<Vec<[u32; 8]>>,
    pub(super) new_tic_epoch: Option<u64>,
    pub(super) new_tsc_epoch: Option<u64>,
    pub(super) new_global_epoch: Option<u64>,
    pub(super) new_armed_epoch: Option<u64>,
    pub(super) resident: Vec<ResidentTexBinding>,
    /// True when one or more previously-unmapped TIC slots became mapped and were queued in
    /// `changed_tics` so they can also register as resident/mip-chain candidates.
    pub(super) reprobed_unmapped: bool,
}

pub(super) enum HeapCacheOutcome {
    HitNone,
    HitResidentOnly(Vec<ResidentTexBinding>),
    IncrementalPatch(HeapIncrementalPatch),
    Miss(HeapMissReason),
}

/// Validates that the worker's currently-synced bindless heap still matches the guest TIC/TSC
/// pools and texture backing epochs so subsequent bindless draws skip re-walking all TIC slots.
pub(super) const HEAP_SLOT_BITSET_WORDS: usize =
    (viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT as usize).div_ceil(64);

/// Pre-sorted physical range interval indexing `crop_slot_indices` and `mip_chain_slots`
/// so write notifications reject disjoint surfaces in O(1)/O(log N) instead of scanning every
/// mip-chain slice on every draw, clear, or blit.
pub(super) struct CropMipInterval {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) prefix_max_end: u64,
    /// `false` indexes `resident_slots`, `true` indexes `mip_chain_slots`.
    pub(super) is_mip_chain: bool,
    pub(super) vec_idx: u32,
}

pub(super) struct CachedBindlessHeapState {
    pub(super) header_pool: Maxwell3dDescriptorPool,
    pub(super) sampler_pool: Maxwell3dDescriptorPool,
    pub(super) via_header_index: bool,
    /// Exact TIC slots that returned `UnmappedGpuVa` when resolved; probed selectively on
    /// pure-map generation changes without disabling incremental invalidation for mapped slots.
    pub(super) unmapped_tic_slots: Vec<u32>,
    /// Invalidation-only mapping generation (`effective_mapping_epochs`) compatible with
    /// `GpuMemoryBus::invalidated_ranges_since`.
    pub(super) gmmu_gen: u64,
    /// Invalidation-only host mapping epoch (`effective_mapping_epochs`).
    pub(super) host_epoch: Option<u64>,
    /// Full mapping generation (`gmmu_mapping_generation`) checked only when `unmapped_tic_slots`
    /// is non-empty to detect newly-mapped backing memory for previously-unmapped TICs.
    pub(super) raw_gmmu_gen: Option<u64>,
    /// Full host mapping epoch (`host_mapping_epoch`) paired with `raw_gmmu_gen`.
    pub(super) raw_host_epoch: Option<u64>,
    pub(super) mirror_epoch: u64,
    pub(super) topology_epoch: u64,
    pub(super) land_epoch: u64,
    pub(super) all_resident_dirty: bool,
    pub(super) skipped_stale_resident: bool,
    pub(super) tic_epoch: u64,
    pub(super) tic_region_epochs: ArmedRegionEpochs,
    pub(super) tic_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    /// Independent `armed_invalidation_epoch` snapshot for `tic_page_stamps` so an unarmed
    /// texture or TSC pool never forces per-draw TIC validation.
    pub(super) tic_armed_epoch: Option<u64>,
    /// Submit sequence and global write epoch at which an unarmed TIC pool was last validated.
    pub(super) tic_checked_submit_seq: u64,
    pub(super) tic_checked_global: Option<u64>,
    /// Submit sequence before which `arm_ro_gpu_range` is skipped on an unarmable TIC pool.
    pub(super) tic_arm_retry_submit: u64,
    /// Cached little-endian byte mirror of `tic_words` and single-span physical base for zero-copy
    /// `bytes_equal_physical` validation when TIC pages are unarmed.
    pub(super) tic_raw_bytes: Vec<u8>,
    pub(super) tic_phys_addr: Option<u64>,
    pub(super) tsc_epoch: u64,
    pub(super) tsc_region_epochs: ArmedRegionEpochs,
    pub(super) tsc_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    /// Independent `armed_invalidation_epoch` snapshot for `tsc_page_stamps`.
    pub(super) tsc_armed_epoch: Option<u64>,
    /// Submit sequence and global write epoch at which an unarmed TSC pool was last validated.
    pub(super) tsc_checked_submit_seq: u64,
    pub(super) tsc_checked_global: Option<u64>,
    /// Submit sequence before which `arm_ro_gpu_range` is skipped on an unarmable TSC pool.
    pub(super) tsc_arm_retry_submit: u64,
    /// Cached little-endian byte mirror of `tsc_words` and single-span physical base for zero-copy
    /// `bytes_equal_physical` validation when TSC pages are unarmed.
    pub(super) tsc_raw_bytes: Vec<u8>,
    pub(super) tsc_phys_addr: Option<u64>,
    pub(super) global_write_epoch: Option<u64>,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` when every TIC, TSC, and watched
    /// texture page in this heap is RO-armed (`None` if any range lacks RO page stamps).
    pub(super) armed_invalidation_epoch: Option<u64>,
    /// Independent `armed_invalidation_epoch` snapshot covering all RO-armed entries in
    /// `watched_ranges` / `watched_regions`, allowing O(1) skip even if a few slots are unarmed.
    pub(super) watched_armed_epoch: Option<u64>,
    /// `(slot, gpu_va, len, region_epoch, page_stamps)` covering resolved static textures.
    pub(super) watched_ranges: Vec<WatchedHeapRange>,
    /// Where the texture of a slot is or last was in `watched_ranges`.
    pub(super) watch_of_slot: FxHashMap<u32, usize>,
    /// Indices into `watched_ranges` whose `page_stamps` are empty (unarmed/volatile), checked
    /// separately without wiping `watched_regions` for all other RO-armed textures.
    pub(super) unarmed_watch_indices: Vec<usize>,
    /// 2 MiB physical region index (`page_idx >> 9`) -> `(last_epoch, watched_ranges indices)`
    /// for `O(unique_2mib_regions)` validation instead of `O(num_textures)` VA walks.
    pub(super) watched_regions: Vec<(usize, u64, Vec<usize>)>,
    /// Maps `region_idx` -> index in `watched_regions`.
    pub(super) watched_region_map: FxHashMap<usize, usize>,
    /// Resident RT slots currently bound in the heap (`Direct` vs `FeedbackCopy` re-evaluated per draw).
    pub(super) resident_slots: Vec<CachedHeapResidentSlot>,
    /// Assembled multi-mip 2D, 2DArray, and Cubemap resident slots bound in the heap.
    pub(super) mip_chain_slots: Vec<CachedHeapMipChainSlot>,
    /// Indices into `resident_slots` that carry `copy_extent.is_some()` (typically 0–2 slots),
    /// avoiding an `O(resident_slots)` scan on every draw/clear/blit/compute write.
    pub(super) crop_slot_indices: Vec<usize>,
    /// Indices into `resident_slots` currently marked `crop_dirty == true`.
    pub(super) dirty_crop_slots: Vec<usize>,
    /// Indices into `mip_chain_slots` currently marked `dirty == true`.
    pub(super) dirty_mip_chain_slots: Vec<usize>,
    /// Sorted augmented interval table across all cropped resident slots and mip-chain slices.
    pub(super) crop_mip_intervals: Vec<CropMipInterval>,
    /// Inclusive minimum physical byte address across `crop_mip_intervals` (`u64::MAX` if empty).
    pub(super) crop_mip_phys_min: u64,
    /// Exclusive maximum physical byte address across `crop_mip_intervals` (`0` if empty).
    pub(super) crop_mip_phys_max: u64,
    /// All resident-eligible TIC slots from the last full heap walk, indexed by first physical range start.
    pub(super) resident_candidates: Vec<CachedHeapCandidateSlot>,
    pub(super) candidates_by_first_phys: FxHashMap<u64, Vec<usize>>,
    /// Uncompressed `BlockLinear` cubemap / multi-mip / 2DArray TIC candidates indexed by slice-0 physical start.
    pub(super) mip_chain_candidates: Vec<CachedHeapMipChainCandidate>,
    pub(super) mip_candidates_by_first_phys: FxHashMap<u64, Vec<usize>>,
    pub(super) tic_words: Vec<[u32; 8]>,
    pub(super) tsc_words: Vec<[u32; 8]>,
    pub(super) texture_count: u64,
    pub(super) skipped: u64,
    /// Reusable bitsets avoiding 4 KiB stack memsets on every `check_cache` hit.
    pub(super) scratch_changed_tic_bits: Box<[u64; HEAP_SLOT_BITSET_WORDS]>,
    pub(super) scratch_resolved_slot_bits: Box<[u64; HEAP_SLOT_BITSET_WORDS]>,
    /// Reusable raw descriptor pool read buffer avoiding per-check heap allocations.
    pub(super) scratch_pool_bytes: Vec<u8>,
}

#[expect(
    clippy::option_option,
    reason = "outer None is no match, inner None is a match that leaves the slot empty"
)]
fn match_candidate_against_snapshot(
    c: &CachedHeapCandidateSlot,
    snap: &ResidentSurfaceSnapshot,
    bus: &dyn GpuMemoryBus,
) -> Option<Option<CachedHeapResidentSlot>> {
    if !starts_with(&snap.key, &c.phys_ranges) {
        return None;
    }
    let view = TextureLevel::whole(&c.tic, c.vk_format)?.view_of(&snap.key, snap.base_format)?;
    if !snap.dirty_on_gpu {
        let foot: u64 = c.phys_ranges.iter().map(|&(_, l)| l).sum();
        let clean_valid = !snap.page_stamps.is_empty()
            && ((foot > 0
                && snap.region_write_epoch.is_some()
                && bus.region_write_epoch_for_gpu_range(c.tic.address, ByteLen::new(foot))
                    == snap.region_write_epoch)
                || bus.validate_gpu_page_epochs(&snap.page_stamps));
        if !clean_valid {
            // Matched candidate, but surface is stale in guest RAM.
            return Some(None);
        }
    }
    let copy_extent = view.copied.then_some((c.tic.width, c.tic.height));
    Some(Some(CachedHeapResidentSlot {
        slot: c.slot,
        handle: snap.handle,
        surface_key: snap.key.clone(),
        vk_format: view.vk_format,
        aspect: view.aspect,
        swizzle: c.swizzle,
        view_type: c.view_type,
        sampler: Maxwell3dSamplerConfig::default(),
        copy_extent,
        crop_dirty: copy_extent.is_some(),
    }))
}

/// Changed descriptors above this count rebuild the heap instead of patching it.
const MAX_INCREMENTAL_HEAP_PATCH: usize = 2048;

impl CachedBindlessHeapState {
    #[inline]
    pub(super) fn refresh_has_crop_slots(&mut self) {
        self.crop_slot_indices.clear();
        self.dirty_crop_slots.clear();
        self.dirty_mip_chain_slots.clear();
        self.crop_mip_intervals.clear();
        for (idx, r) in self.resident_slots.iter().enumerate() {
            if r.copy_extent.is_some() {
                self.crop_slot_indices.push(idx);
                if r.crop_dirty {
                    self.dirty_crop_slots.push(idx);
                }
                if let Ok(vec_idx) = u32::try_from(idx) {
                    for &(s, l) in r.surface_key.phys_ranges.iter() {
                        if l > 0 {
                            self.crop_mip_intervals.push(CropMipInterval {
                                start: s,
                                end: s.saturating_add(l),
                                prefix_max_end: 0,
                                is_mip_chain: false,
                                vec_idx,
                            });
                        }
                    }
                }
            }
        }
        for (idx, mc) in self.mip_chain_slots.iter().enumerate() {
            if mc.dirty {
                self.dirty_mip_chain_slots.push(idx);
            }
            if let Ok(vec_idx) = u32::try_from(idx) {
                for MipChainSlice { surface: k, .. } in mc.mips.iter() {
                    for &(s, l) in k.phys_ranges.iter() {
                        if l > 0 {
                            self.crop_mip_intervals.push(CropMipInterval {
                                start: s,
                                end: s.saturating_add(l),
                                prefix_max_end: 0,
                                is_mip_chain: true,
                                vec_idx,
                            });
                        }
                    }
                }
            }
        }
        self.crop_mip_intervals.sort_unstable_by_key(|iv| iv.start);
        let mut max_end = 0u64;
        for iv in &mut self.crop_mip_intervals {
            max_end = max_end.max(iv.end);
            iv.prefix_max_end = max_end;
        }
        self.crop_mip_phys_min = self
            .crop_mip_intervals
            .first()
            .map_or(u64::MAX, |iv| iv.start);
        self.crop_mip_phys_max = max_end;
    }

    /// Follows the guest memory of a texture, in place of the one that its slot had.
    pub(super) fn watch(&mut self, texture: WatchedHeapRange, bus: &dyn GpuMemoryBus) {
        let slot = texture.0;
        let stamps = Arc::clone(&texture.4);
        self.unwatch(slot);
        let at = *self
            .watch_of_slot
            .entry(slot)
            .or_insert(self.watched_ranges.len());
        if let Some(place) = self.watched_ranges.get_mut(at) {
            *place = texture;
        } else {
            self.watched_ranges.push(texture);
        }
        if stamps.is_empty() {
            self.unarmed_watch_indices.push(at);
            self.armed_invalidation_epoch = None;
        }
        let mut last_region = None;
        for &(page, _) in stamps.iter() {
            let region = usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT);
            let Ok(region) = region else { continue };
            if last_region.replace(region) == Some(region) {
                continue;
            }
            let Some(epoch) = read_armed_region_epoch(bus, region) else {
                continue;
            };
            if let Some(&place) = self.watched_region_map.get(&region)
                && let Some((_, _, textures)) = self.watched_regions.get_mut(place)
            {
                // The epoch stays: the others in the region may have changed since they were
                // compared with it.
                if !textures.contains(&at) {
                    textures.push(at);
                }
            } else {
                self.watched_region_map
                    .insert(region, self.watched_regions.len());
                self.watched_regions.push((region, epoch, vec![at]));
            }
        }
    }

    pub(super) fn unwatch(&mut self, slot: u32) {
        if let Some(&at) = self.watch_of_slot.get(&slot) {
            if let Some(watched) = self.watched_ranges.get_mut(at) {
                watched.0 = u32::MAX;
            }
            self.unarmed_watch_indices.retain(|&unarmed| unarmed != at);
        }
    }

    #[inline]
    pub(super) fn mark_crop_dirty_for_ranges(&mut self, written: &[(u64, u64)]) {
        if written.is_empty() || self.crop_mip_intervals.is_empty() {
            return;
        }
        if self.dirty_crop_slots.len() == self.crop_slot_indices.len()
            && self.dirty_mip_chain_slots.len() == self.mip_chain_slots.len()
        {
            return;
        }
        for &(ws, wl) in written {
            if wl == 0 {
                continue;
            }
            let we = ws.saturating_add(wl);
            if we <= self.crop_mip_phys_min || ws >= self.crop_mip_phys_max {
                continue;
            }
            let mut i = self.crop_mip_intervals.partition_point(|iv| iv.start < we);
            while i > 0 {
                i = i.saturating_sub(1);
                let Some(iv) = self.crop_mip_intervals.get(i) else {
                    break;
                };
                if iv.prefix_max_end <= ws {
                    break;
                }
                if iv.end > ws {
                    let idx = iv.vec_idx as usize;
                    if iv.is_mip_chain {
                        if let Some(mc) = self.mip_chain_slots.get_mut(idx)
                            && !mc.dirty
                        {
                            mc.dirty = true;
                            self.dirty_mip_chain_slots.push(idx);
                        }
                    } else if let Some(r) = self.resident_slots.get_mut(idx)
                        && !r.crop_dirty
                    {
                        r.crop_dirty = true;
                        self.dirty_crop_slots.push(idx);
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "checks each dependency of the heap from cheapest to dearest; tic and tsc are the hardware names of the two descriptor pools"
    )]
    pub(super) fn check_cache(
        &mut self,
        header_pool: Maxwell3dDescriptorPool,
        sampler_pool: Maxwell3dDescriptorPool,
        via_header_index: bool,
        mirror_epoch: u64,
        topology_epoch: u64,
        land_epoch: u64,
        snapshots: &[ResidentSurfaceSnapshot],
        active_write_ranges: &[(u64, u64)],
        general_feedback: bool,
        submit_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> HeapCacheOutcome {
        if self.header_pool != header_pool
            || self.sampler_pool != sampler_pool
            || self.via_header_index != via_header_index
        {
            return HeapCacheOutcome::Miss(HeapMissReason::Other);
        }
        let (cur_gmmu_opt, cur_host) = effective_mapping_epochs(bus);
        let Some(cur_gmmu_val) = cur_gmmu_opt else {
            return HeapCacheOutcome::Miss(HeapMissReason::Other);
        };
        let mapping_changed = cur_gmmu_val != self.gmmu_gen || cur_host != self.host_epoch;
        let (cur_raw_gmmu, cur_raw_host) = if self.unmapped_tic_slots.is_empty() {
            (self.raw_gmmu_gen, self.raw_host_epoch)
        } else {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        };
        let raw_map_changed = !self.unmapped_tic_slots.is_empty()
            && (cur_raw_gmmu != self.raw_gmmu_gen || cur_raw_host != self.raw_host_epoch);
        let mut inval_gpu_vas: Vec<(u64, u64)> = Vec::new();
        let mut inval_phys: Vec<(u64, u64)> = Vec::new();
        let incremental_inval = mapping_changed
            && bus.invalidated_ranges_since(
                self.gmmu_gen,
                self.host_epoch.unwrap_or(0),
                &mut inval_gpu_vas,
                &mut inval_phys,
            );
        let mut reprobed_unmapped = false;
        let cur_global = bus.global_write_epoch();
        let cur_armed = bus.armed_invalidation_epoch();
        let mut changed_tics: Vec<(u32, [u32; 8])> = Vec::new();
        let mut changed_tscs: Vec<(u32, [u32; 8])> = Vec::new();
        let mut new_tic_words: Option<Vec<[u32; 8]>> = None;
        let mut new_tsc_words: Option<Vec<[u32; 8]>> = None;
        let mut new_tic_epoch: Option<u64> = None;
        let mut new_tsc_epoch: Option<u64> = None;
        let mark_changed_tic = |bits: &mut [u64; HEAP_SLOT_BITSET_WORDS], slot: u32| -> bool {
            let idx = (slot >> 6) as usize;
            let mask = 1u64 << (slot & 63);
            if let Some(word) = bits.get_mut(idx) {
                let was_set = (*word & mask) != 0;
                *word |= mask;
                !was_set
            } else {
                true
            }
        };
        let clear_slot_bits_from_tics =
            |bits: &mut [u64; HEAP_SLOT_BITSET_WORDS], tics: &[(u32, [u32; 8])]| {
                for &(slot, _) in tics {
                    if let Some(word) = bits.get_mut((slot >> 6) as usize) {
                        *word = 0;
                    }
                }
            };
        let all_heap_armed = self.armed_invalidation_epoch.is_some() || cur_armed.is_none();
        let static_unchanged = if !mapping_changed
            && all_heap_armed
            && ((self.armed_invalidation_epoch.is_some()
                && cur_armed == self.armed_invalidation_epoch)
                || (self.global_write_epoch.is_some() && cur_global == self.global_write_epoch))
        {
            true
        } else {
            let tic_count = header_pool
                .limit
                .saturating_add(1)
                .min(viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT);
            let tic_bytes = u64::from(tic_count).saturating_mul(32);
            let tic_mapping_changed = mapping_changed
                && (!incremental_inval
                    || va_range_overlaps_any(header_pool.address.get(), tic_bytes, &inval_gpu_vas)
                    || page_stamps_overlap_phys(&self.tic_page_stamps, &inval_phys));
            let tic_armed = !self.tic_page_stamps.is_empty() || cur_armed.is_none();
            if header_pool.address.get() != 0 {
                if tic_mapping_changed {
                    self.tic_phys_addr = None;
                }
                let tic_same_submit = submit_seq != 0 && self.tic_checked_submit_seq == submit_seq;
                if !tic_mapping_changed
                    && tic_armed
                    && ((self.tic_armed_epoch.is_some() && cur_armed == self.tic_armed_epoch)
                        || self.tic_region_epochs.is_valid(bus))
                {
                    // TIC pool armed epoch or 2 MiB region(s) untouched: skip GMMU range walk.
                    if cur_armed.is_some() && !self.tic_page_stamps.is_empty() {
                        self.tic_armed_epoch = cur_armed;
                    }
                } else if !tic_mapping_changed
                    && !tic_armed
                    && tic_same_submit
                    && ((cur_global.is_some() && cur_global == self.tic_checked_global)
                        || bus.region_write_epoch_for_gpu_range(
                            header_pool.address,
                            ByteLen::new(tic_bytes),
                        ) == Some(self.tic_epoch))
                {
                    // Unarmed TIC pool already validated in this GPFIFO submit and untouched by
                    // any GPU write since then.
                    self.tic_checked_global = cur_global;
                } else {
                    let cur_tic = bus.region_write_epoch_for_gpu_range(
                        header_pool.address,
                        ByteLen::new(tic_bytes),
                    );
                    if tic_mapping_changed || !tic_armed || cur_tic != Some(self.tic_epoch) {
                        if !self.tic_page_stamps.is_empty()
                            && bus.validate_gpu_page_epochs_for_range(
                                header_pool.address,
                                ByteLen::new(tic_bytes),
                                &self.tic_page_stamps,
                            )
                        {
                            if let Some(ep) = cur_tic {
                                self.tic_epoch = ep;
                            }
                            self.tic_region_epochs =
                                ArmedRegionEpochs::capture(bus, &self.tic_page_stamps);
                            self.tic_armed_epoch = cur_armed;
                        } else {
                            let expected_bytes = self.tic_words.len().saturating_mul(32);
                            if !tic_mapping_changed
                                && expected_bytes
                                    == usize::try_from(tic_bytes).unwrap_or(usize::MAX)
                            {
                                if self.tic_raw_bytes.len() != expected_bytes {
                                    words_to_le_bytes(&self.tic_words, &mut self.tic_raw_bytes);
                                }
                                if self.tic_phys_addr.is_none() {
                                    self.tic_phys_addr = bus.resolve_single_span_phys(
                                        header_pool.address,
                                        ByteLen::new(tic_bytes),
                                    );
                                }
                            }
                            let phys_unchanged = !tic_mapping_changed
                                && self.tic_raw_bytes.len() == expected_bytes
                                && self.tic_phys_addr.is_some_and(|pa| {
                                    bus.bytes_equal_physical(pa, &self.tic_raw_bytes) == Some(true)
                                });
                            if phys_unchanged {
                                self.tic_checked_submit_seq = submit_seq;
                                self.tic_checked_global = cur_global;
                                if let Some(ep) = cur_tic {
                                    self.tic_epoch = ep;
                                }
                                if submit_seq == 0 || submit_seq >= self.tic_arm_retry_submit {
                                    let pre_tic_arm = bus.armed_invalidation_epoch();
                                    self.tic_page_stamps = bus
                                        .arm_ro_gpu_range(
                                            header_pool.address,
                                            ByteLen::new(tic_bytes),
                                        )
                                        .ok()
                                        .flatten()
                                        .map_or_else(|| Arc::from([]), Arc::from);
                                    if self.tic_page_stamps.is_empty() {
                                        self.tic_arm_retry_submit = submit_seq.saturating_add(64);
                                    } else {
                                        self.tic_region_epochs =
                                            ArmedRegionEpochs::capture(bus, &self.tic_page_stamps);
                                        self.tic_armed_epoch = pre_tic_arm;
                                    }
                                }
                            } else if let Ok(raw_len) = read_descriptor_pool_into(
                                header_pool,
                                tic_count,
                                bus,
                                &mut self.scratch_pool_bytes,
                            ) && raw_len == expected_bytes
                            {
                                let raw_slice =
                                    self.scratch_pool_bytes.get(..raw_len).unwrap_or(&[]);
                                let mut can_patch = true;
                                for (idx, (&old_w, chunk32)) in self
                                    .tic_words
                                    .iter()
                                    .zip(raw_slice.as_chunks::<32>().0.iter())
                                    .enumerate()
                                {
                                    let mut new_w = [0u32; 8];
                                    for (dst, c4) in
                                        new_w.iter_mut().zip(chunk32.as_chunks::<4>().0)
                                    {
                                        *dst = u32::from_le_bytes(*c4);
                                    }
                                    if old_w != new_w {
                                        if let Ok(slot) = u32::try_from(idx) {
                                            let _ = mark_changed_tic(
                                                &mut self.scratch_changed_tic_bits,
                                                slot,
                                            );
                                            changed_tics.push((slot, new_w));
                                        }
                                        if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                            can_patch = false;
                                            break;
                                        }
                                    }
                                }
                                if !can_patch {
                                    clear_slot_bits_from_tics(
                                        &mut self.scratch_changed_tic_bits,
                                        &changed_tics,
                                    );
                                    return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                                }
                                if changed_tics.is_empty() {
                                    // TIC words are unchanged across the epoch/mapping bump; re-arm
                                    // RO stamps in place (with backoff if unarmable) instead of
                                    // throwing away the whole bindless heap.
                                    self.tic_checked_submit_seq = submit_seq;
                                    self.tic_checked_global = cur_global;
                                    if self.tic_raw_bytes.len() != raw_len {
                                        self.tic_raw_bytes.clear();
                                        self.tic_raw_bytes.extend_from_slice(raw_slice);
                                    }
                                    if submit_seq == 0 || submit_seq >= self.tic_arm_retry_submit {
                                        let pre_tic_arm = bus.armed_invalidation_epoch();
                                        self.tic_page_stamps = bus
                                            .arm_ro_gpu_range(
                                                header_pool.address,
                                                ByteLen::new(tic_bytes),
                                            )
                                            .ok()
                                            .flatten()
                                            .map_or_else(|| Arc::from([]), Arc::from);
                                        if self.tic_page_stamps.is_empty() {
                                            self.tic_arm_retry_submit =
                                                submit_seq.saturating_add(64);
                                        }
                                        self.tic_region_epochs =
                                            ArmedRegionEpochs::capture(bus, &self.tic_page_stamps);
                                        self.tic_armed_epoch = (!self.tic_page_stamps.is_empty())
                                            .then_some(pre_tic_arm)
                                            .flatten();
                                    }
                                    if let Some(ep) = cur_tic {
                                        self.tic_epoch = ep;
                                    }
                                } else {
                                    new_tic_words = Some(decode_pool_words_from_bytes(raw_slice));
                                    new_tic_epoch = cur_tic;
                                }
                            } else {
                                return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                            }
                        }
                    } else if !self.tic_page_stamps.is_empty() {
                        self.tic_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tic_page_stamps);
                        self.tic_armed_epoch = cur_armed;
                    }
                }
            }
            let sampler_limit = if via_header_index {
                header_pool.limit
            } else {
                sampler_pool.limit
            };
            let tsc_count = sampler_limit
                .saturating_add(1)
                .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT);
            let tsc_bytes = u64::from(tsc_count).saturating_mul(32);
            let tsc_mapping_changed = mapping_changed
                && (!incremental_inval
                    || va_range_overlaps_any(
                        sampler_pool.address.get(),
                        tsc_bytes,
                        &inval_gpu_vas,
                    )
                    || page_stamps_overlap_phys(&self.tsc_page_stamps, &inval_phys));
            let tsc_armed = !self.tsc_page_stamps.is_empty() || cur_armed.is_none();
            if sampler_pool.address.get() != 0 {
                if tsc_mapping_changed {
                    self.tsc_phys_addr = None;
                }
                let tsc_same_submit = submit_seq != 0 && self.tsc_checked_submit_seq == submit_seq;
                if !tsc_mapping_changed
                    && tsc_armed
                    && ((self.tsc_armed_epoch.is_some() && cur_armed == self.tsc_armed_epoch)
                        || self.tsc_region_epochs.is_valid(bus))
                {
                    // TSC pool armed epoch or 2 MiB region(s) untouched: skip GMMU range walk.
                    if cur_armed.is_some() && !self.tsc_page_stamps.is_empty() {
                        self.tsc_armed_epoch = cur_armed;
                    }
                } else if !tsc_mapping_changed
                    && !tsc_armed
                    && tsc_same_submit
                    && ((cur_global.is_some() && cur_global == self.tsc_checked_global)
                        || bus.region_write_epoch_for_gpu_range(
                            sampler_pool.address,
                            ByteLen::new(tsc_bytes),
                        ) == Some(self.tsc_epoch))
                {
                    // Unarmed TSC pool already validated in this GPFIFO submit and untouched by
                    // any GPU write since then.
                    self.tsc_checked_global = cur_global;
                } else {
                    let cur_tsc = bus.region_write_epoch_for_gpu_range(
                        sampler_pool.address,
                        ByteLen::new(tsc_bytes),
                    );
                    if tsc_mapping_changed || !tsc_armed || cur_tsc != Some(self.tsc_epoch) {
                        if !self.tsc_page_stamps.is_empty()
                            && bus.validate_gpu_page_epochs_for_range(
                                sampler_pool.address,
                                ByteLen::new(tsc_bytes),
                                &self.tsc_page_stamps,
                            )
                        {
                            if let Some(ep) = cur_tsc {
                                self.tsc_epoch = ep;
                            }
                            self.tsc_region_epochs =
                                ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps);
                            self.tsc_armed_epoch = cur_armed;
                        } else {
                            let expected_bytes = self.tsc_words.len().saturating_mul(32);
                            if !tsc_mapping_changed
                                && expected_bytes
                                    == usize::try_from(tsc_bytes).unwrap_or(usize::MAX)
                            {
                                if self.tsc_raw_bytes.len() != expected_bytes {
                                    words_to_le_bytes(&self.tsc_words, &mut self.tsc_raw_bytes);
                                }
                                if self.tsc_phys_addr.is_none() {
                                    self.tsc_phys_addr = bus.resolve_single_span_phys(
                                        sampler_pool.address,
                                        ByteLen::new(tsc_bytes),
                                    );
                                }
                            }
                            let phys_unchanged = !tsc_mapping_changed
                                && self.tsc_raw_bytes.len() == expected_bytes
                                && self.tsc_phys_addr.is_some_and(|pa| {
                                    bus.bytes_equal_physical(pa, &self.tsc_raw_bytes) == Some(true)
                                });
                            if phys_unchanged {
                                self.tsc_checked_submit_seq = submit_seq;
                                self.tsc_checked_global = cur_global;
                                if let Some(ep) = cur_tsc {
                                    self.tsc_epoch = ep;
                                }
                                if submit_seq == 0 || submit_seq >= self.tsc_arm_retry_submit {
                                    let pre_tsc_arm = bus.armed_invalidation_epoch();
                                    self.tsc_page_stamps = bus
                                        .arm_ro_gpu_range(
                                            sampler_pool.address,
                                            ByteLen::new(tsc_bytes),
                                        )
                                        .ok()
                                        .flatten()
                                        .map_or_else(|| Arc::from([]), Arc::from);
                                    if self.tsc_page_stamps.is_empty() {
                                        self.tsc_arm_retry_submit = submit_seq.saturating_add(64);
                                    } else {
                                        self.tsc_region_epochs =
                                            ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps);
                                        self.tsc_armed_epoch = pre_tsc_arm;
                                    }
                                }
                            } else if let Ok(raw_len) = read_descriptor_pool_into(
                                sampler_pool,
                                tsc_count,
                                bus,
                                &mut self.scratch_pool_bytes,
                            ) && raw_len == expected_bytes
                            {
                                let raw_slice =
                                    self.scratch_pool_bytes.get(..raw_len).unwrap_or(&[]);
                                let mut can_patch = true;
                                for (idx, (&old_w, chunk32)) in self
                                    .tsc_words
                                    .iter()
                                    .zip(raw_slice.as_chunks::<32>().0.iter())
                                    .enumerate()
                                {
                                    let mut new_w = [0u32; 8];
                                    for (dst, c4) in
                                        new_w.iter_mut().zip(chunk32.as_chunks::<4>().0)
                                    {
                                        *dst = u32::from_le_bytes(*c4);
                                    }
                                    if old_w != new_w {
                                        if new_w == [0u32; 8] && old_w != [0u32; 8] {
                                            can_patch = false;
                                            break;
                                        }
                                        if let Ok(slot) = u32::try_from(idx) {
                                            changed_tscs.push((slot, new_w));
                                        }
                                        if changed_tscs.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                            can_patch = false;
                                            break;
                                        }
                                    }
                                }
                                if !can_patch {
                                    clear_slot_bits_from_tics(
                                        &mut self.scratch_changed_tic_bits,
                                        &changed_tics,
                                    );
                                    return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                                }
                                if changed_tscs.is_empty() {
                                    self.tsc_checked_submit_seq = submit_seq;
                                    self.tsc_checked_global = cur_global;
                                    if self.tsc_raw_bytes.len() != raw_len {
                                        self.tsc_raw_bytes.clear();
                                        self.tsc_raw_bytes.extend_from_slice(raw_slice);
                                    }
                                    if submit_seq == 0 || submit_seq >= self.tsc_arm_retry_submit {
                                        let pre_tsc_arm = bus.armed_invalidation_epoch();
                                        self.tsc_page_stamps = bus
                                            .arm_ro_gpu_range(
                                                sampler_pool.address,
                                                ByteLen::new(tsc_bytes),
                                            )
                                            .ok()
                                            .flatten()
                                            .map_or_else(|| Arc::from([]), Arc::from);
                                        if self.tsc_page_stamps.is_empty() {
                                            self.tsc_arm_retry_submit =
                                                submit_seq.saturating_add(64);
                                        }
                                        self.tsc_region_epochs =
                                            ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps);
                                        self.tsc_armed_epoch = (!self.tsc_page_stamps.is_empty())
                                            .then_some(pre_tsc_arm)
                                            .flatten();
                                    }
                                    if let Some(ep) = cur_tsc {
                                        self.tsc_epoch = ep;
                                    }
                                } else {
                                    new_tsc_words = Some(decode_pool_words_from_bytes(raw_slice));
                                    new_tsc_epoch = cur_tsc;
                                }
                            } else {
                                return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                            }
                        }
                    } else if !self.tsc_page_stamps.is_empty() {
                        self.tsc_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps);
                        self.tsc_armed_epoch = cur_armed;
                    }
                }
            }
            let armed_watches_unchanged = !mapping_changed
                && self.watched_armed_epoch.is_some()
                && cur_armed == self.watched_armed_epoch;
            if armed_watches_unchanged {
                // Every RO-armed watched texture stayed untouched since `watched_armed_epoch`;
                // only check any unarmed watched slots (typically 0).
            } else if (!mapping_changed || incremental_inval)
                && read_armed_region_epoch(bus, 0).is_some()
                && !self.watched_regions.is_empty()
            {
                // Fast path: either mappings are unchanged or we have exact invalidated VA/PA
                // ranges. Check each unique 2 MiB physical region's armed-invalidation epoch with
                // a single atomic load (completely immune to inline cbufs / unarmed writes in the
                // same 2 MiB region and armed disarms in other regions).
                let mut invalidated_watch_indices: Vec<usize> = Vec::new();
                for (region_idx, last_epoch, entry_indices) in &mut self.watched_regions {
                    let Some(cur_ep) = read_armed_region_epoch(bus, *region_idx) else {
                        return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                    };
                    let phys_inval =
                        incremental_inval && region_idx_overlaps_phys(*region_idx, &inval_phys);
                    if cur_ep == *last_epoch && !phys_inval {
                        continue;
                    }
                    *last_epoch = cur_ep;
                    for &w_idx in entry_indices.iter() {
                        let Some(&(slot, va, len, _ep, ref page_stamps)) =
                            self.watched_ranges.get(w_idx)
                        else {
                            continue;
                        };
                        if slot == u32::MAX {
                            continue;
                        }
                        let still_valid = if page_stamps.is_empty() {
                            false
                        } else if phys_inval {
                            bus.validate_gpu_page_epochs_for_range(va, len, page_stamps)
                        } else {
                            bus.validate_gpu_page_epochs(page_stamps)
                        };
                        if !still_valid {
                            if let Some(&words) = new_tic_words
                                .as_ref()
                                .unwrap_or(&self.tic_words)
                                .get(usize::try_from(slot).unwrap_or(usize::MAX))
                            {
                                if mark_changed_tic(&mut self.scratch_changed_tic_bits, slot) {
                                    changed_tics.push((slot, words));
                                }
                                if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                    clear_slot_bits_from_tics(
                                        &mut self.scratch_changed_tic_bits,
                                        &changed_tics,
                                    );
                                    return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                                }
                                invalidated_watch_indices.push(w_idx);
                            } else {
                                clear_slot_bits_from_tics(
                                    &mut self.scratch_changed_tic_bits,
                                    &changed_tics,
                                );
                                return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                            }
                        }
                    }
                }
                for w_idx in invalidated_watch_indices {
                    if let Some(entry) = self.watched_ranges.get_mut(w_idx) {
                        entry.0 = u32::MAX;
                    }
                }
                if incremental_inval && !inval_gpu_vas.is_empty() {
                    for (slot, va, len, expected_epoch, page_stamps) in &mut self.watched_ranges {
                        if *slot == u32::MAX
                            || page_stamps.is_empty()
                            || !va_range_overlaps_any(va.get(), len.get(), &inval_gpu_vas)
                        {
                            continue;
                        }
                        if bus.validate_gpu_page_epochs_for_range(*va, *len, page_stamps) {
                            if let Some(ep) = bus.region_write_epoch_for_gpu_range(*va, *len) {
                                *expected_epoch = ep;
                            }
                        } else if let Some(&words) = new_tic_words
                            .as_ref()
                            .unwrap_or(&self.tic_words)
                            .get(usize::try_from(*slot).unwrap_or(usize::MAX))
                        {
                            let s = *slot;
                            if mark_changed_tic(&mut self.scratch_changed_tic_bits, s) {
                                changed_tics.push((s, words));
                            }
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                clear_slot_bits_from_tics(
                                    &mut self.scratch_changed_tic_bits,
                                    &changed_tics,
                                );
                                return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                            }
                            *slot = u32::MAX;
                        } else {
                            clear_slot_bits_from_tics(
                                &mut self.scratch_changed_tic_bits,
                                &changed_tics,
                            );
                            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                        }
                    }
                }
                if cur_armed.is_some() {
                    self.watched_armed_epoch = cur_armed;
                }
            } else if !self.watched_ranges.is_empty() {
                let mut watch_idx = 0usize;
                while let Some((slot, va, len, expected_epoch, page_stamps)) =
                    self.watched_ranges.get_mut(watch_idx)
                {
                    if *slot == u32::MAX || page_stamps.is_empty() {
                        watch_idx = watch_idx.saturating_add(1);
                        continue;
                    }
                    let cur_ep = bus.region_write_epoch_for_gpu_range(*va, *len);
                    if mapping_changed || cur_ep != Some(*expected_epoch) {
                        if bus.validate_gpu_page_epochs_for_range(*va, *len, page_stamps) {
                            if let Some(ep) = cur_ep {
                                *expected_epoch = ep;
                            }
                        } else if let Some(&words) = new_tic_words
                            .as_ref()
                            .unwrap_or(&self.tic_words)
                            .get(usize::try_from(*slot).unwrap_or(usize::MAX))
                        {
                            let s = *slot;
                            if mark_changed_tic(&mut self.scratch_changed_tic_bits, s) {
                                changed_tics.push((s, words));
                            }
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                clear_slot_bits_from_tics(
                                    &mut self.scratch_changed_tic_bits,
                                    &changed_tics,
                                );
                                return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                            }
                            *slot = u32::MAX;
                        } else {
                            clear_slot_bits_from_tics(
                                &mut self.scratch_changed_tic_bits,
                                &changed_tics,
                            );
                            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                        }
                    }
                    watch_idx = watch_idx.saturating_add(1);
                }
                if mapping_changed {
                    let mut regions_ok = read_armed_region_epoch(bus, 0).is_some();
                    if regions_ok {
                        for (region_idx, last_epoch, _) in &mut self.watched_regions {
                            if let Some(ep) = read_armed_region_epoch(bus, *region_idx) {
                                *last_epoch = ep;
                            } else {
                                regions_ok = false;
                                break;
                            }
                        }
                    }
                    if !regions_ok {
                        self.watched_regions.clear();
                        self.watched_region_map.clear();
                    }
                }
                if cur_armed.is_some() {
                    self.watched_armed_epoch = cur_armed;
                }
            }
            if !self.unarmed_watch_indices.is_empty()
                && (mapping_changed
                    || self.global_write_epoch.is_none()
                    || cur_global != self.global_write_epoch)
            {
                let mut write_pos = 0usize;
                let total_unarmed = self.unarmed_watch_indices.len();
                for read_pos in 0..total_unarmed {
                    let Some(&w_idx) = self.unarmed_watch_indices.get(read_pos) else {
                        break;
                    };
                    let Some((slot, va, len, expected_epoch, _)) =
                        self.watched_ranges.get_mut(w_idx)
                    else {
                        continue;
                    };
                    if *slot == u32::MAX {
                        continue;
                    }
                    let cur_ep = bus.region_write_epoch_for_gpu_range(*va, *len);
                    if !mapping_changed && cur_ep == Some(*expected_epoch) {
                        if let Some(dst) = self.unarmed_watch_indices.get_mut(write_pos) {
                            *dst = w_idx;
                        }
                        write_pos = write_pos.saturating_add(1);
                    } else if let Some(&words) = new_tic_words
                        .as_ref()
                        .unwrap_or(&self.tic_words)
                        .get(usize::try_from(*slot).unwrap_or(usize::MAX))
                    {
                        let s = *slot;
                        if mark_changed_tic(&mut self.scratch_changed_tic_bits, s) {
                            changed_tics.push((s, words));
                        }
                        if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                            clear_slot_bits_from_tics(
                                &mut self.scratch_changed_tic_bits,
                                &changed_tics,
                            );
                            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                        }
                        *slot = u32::MAX;
                    } else {
                        clear_slot_bits_from_tics(
                            &mut self.scratch_changed_tic_bits,
                            &changed_tics,
                        );
                        return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                    }
                }
                self.unarmed_watch_indices.truncate(write_pos);
            }
            if changed_tics.is_empty() && changed_tscs.is_empty() {
                self.global_write_epoch = cur_global;
                let all_now_armed = cur_armed.is_some()
                    && self.unarmed_watch_indices.is_empty()
                    && (header_pool.address.get() == 0 || !self.tic_page_stamps.is_empty())
                    && (sampler_pool.address.get() == 0 || !self.tsc_page_stamps.is_empty());
                if all_now_armed {
                    self.armed_invalidation_epoch = cur_armed;
                } else if self.armed_invalidation_epoch.is_some() {
                    self.armed_invalidation_epoch = None;
                }
                if let Some(ep) = new_tic_epoch {
                    self.tic_epoch = ep;
                }
                if let Some(ep) = new_tsc_epoch {
                    self.tsc_epoch = ep;
                }
            }
            true
        };
        if !static_unchanged {
            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
        }
        if raw_map_changed {
            // Only probe previously-unmapped TIC slots on pure-map generation bumps, keeping
            // all already-mapped watched textures on O(1) armed / incremental invalidation paths.
            let mut keep_unmapped = Vec::with_capacity(self.unmapped_tic_slots.len());
            let mut phys_scratch = Vec::new();
            let cur_tic_words = new_tic_words.as_deref().unwrap_or(&self.tic_words);
            for slot in self.unmapped_tic_slots.drain(..) {
                let Some(&words) = cur_tic_words.get(usize::try_from(slot).unwrap_or(usize::MAX))
                else {
                    continue;
                };
                if TicDescriptor::is_null_header(&words) {
                    continue;
                }
                let Ok(decoded_tic) = TicDescriptor::decode(words) else {
                    continue;
                };
                let probe_len = compute_tic_cache_footprint(&decoded_tic)
                    .unwrap_or(1)
                    .max(1);
                phys_scratch.clear();
                let is_now_mapped = match bus.resolve_gpu_physical_ranges(
                    decoded_tic.address,
                    ByteLen::new(probe_len),
                    &mut phys_scratch,
                ) {
                    Ok(()) => !phys_scratch.is_empty(),
                    Err(GpuExecError::UnmappedGpuVa { .. }) => false,
                    Err(_) => bus
                        .region_write_epoch_for_gpu_range(
                            decoded_tic.address,
                            ByteLen::new(probe_len),
                        )
                        .is_some(),
                };
                if is_now_mapped {
                    reprobed_unmapped = true;
                    if mark_changed_tic(&mut self.scratch_changed_tic_bits, slot) {
                        changed_tics.push((slot, words));
                        if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                            clear_slot_bits_from_tics(
                                &mut self.scratch_changed_tic_bits,
                                &changed_tics,
                            );
                            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                        }
                    }
                } else {
                    keep_unmapped.push(slot);
                }
            }
            self.unmapped_tic_slots = keep_unmapped;
            self.raw_gmmu_gen = cur_raw_gmmu;
            self.raw_host_epoch = cur_raw_host;
        }
        let mut any_cand_changed = false;
        if mapping_changed {
            if incremental_inval {
                let mut phys_scratch = Vec::new();
                for cand in &mut self.resident_candidates {
                    if cand.phys_ranges.is_empty() {
                        continue;
                    }
                    if !va_range_overlaps_any(
                        cand.tic.address.get(),
                        cand.footprint,
                        &inval_gpu_vas,
                    ) && !phys_len_ranges_overlap_end_ranges(&cand.phys_ranges, &inval_phys)
                    {
                        continue;
                    }
                    phys_scratch.clear();
                    let resolved = bus
                        .resolve_gpu_physical_ranges(
                            cand.tic.address,
                            ByteLen::new(cand.footprint),
                            &mut phys_scratch,
                        )
                        .is_ok();
                    if resolved && !phys_scratch.is_empty() {
                        join_phys_ranges(&mut phys_scratch);
                        if cand.phys_ranges.as_ref() != phys_scratch.as_slice() {
                            cand.phys_ranges = Arc::from(phys_scratch.as_slice());
                            any_cand_changed = true;
                        }
                    } else {
                        cand.phys_ranges = Arc::from([]);
                        any_cand_changed = true;
                    }
                }
                if any_cand_changed {
                    self.candidates_by_first_phys.clear();
                    for (idx, cand) in self.resident_candidates.iter().enumerate() {
                        if let Some(&(first_phys, _)) = cand.phys_ranges.first() {
                            self.candidates_by_first_phys
                                .entry(first_phys)
                                .or_default()
                                .push(idx);
                        }
                    }
                }
                let mut any_mc_changed = false;
                for cand in &mut self.mip_chain_candidates {
                    if cand.first_slice_phys.is_none()
                        && !va_range_overlaps_any(
                            cand.first_slice_va.get(),
                            cand.first_slice_footprint,
                            &inval_gpu_vas,
                        )
                    {
                        continue;
                    }
                    let phys_hit = cand.first_slice_phys.is_some_and(|p| {
                        phys_len_ranges_overlap_end_ranges(
                            &[(p, cand.first_slice_footprint)],
                            &inval_phys,
                        )
                    });
                    if !va_range_overlaps_any(
                        cand.first_slice_va.get(),
                        cand.first_slice_footprint,
                        &inval_gpu_vas,
                    ) && !phys_hit
                    {
                        continue;
                    }
                    phys_scratch.clear();
                    let new_phys = bus
                        .resolve_gpu_physical_ranges(
                            cand.first_slice_va,
                            ByteLen::new(cand.first_slice_footprint),
                            &mut phys_scratch,
                        )
                        .ok()
                        .and_then(|()| phys_scratch.first().map(|&(p, _)| p));
                    if cand.first_slice_phys != new_phys {
                        cand.first_slice_phys = new_phys;
                        any_mc_changed = true;
                        any_cand_changed = true;
                    }
                }
                if any_mc_changed {
                    self.mip_candidates_by_first_phys.clear();
                    for (idx, cand) in self.mip_chain_candidates.iter().enumerate() {
                        if let Some(first_phys) = cand.first_slice_phys {
                            self.mip_candidates_by_first_phys
                                .entry(first_phys)
                                .or_default()
                                .push(idx);
                        }
                    }
                }
            } else {
                any_cand_changed = true;
                let mut phys_scratch = Vec::new();
                self.candidates_by_first_phys.clear();
                for (idx, cand) in self.resident_candidates.iter_mut().enumerate() {
                    if cand.phys_ranges.is_empty() {
                        continue;
                    }
                    phys_scratch.clear();
                    let resolved = bus
                        .resolve_gpu_physical_ranges(
                            cand.tic.address,
                            ByteLen::new(cand.footprint),
                            &mut phys_scratch,
                        )
                        .is_ok();
                    if resolved && !phys_scratch.is_empty() {
                        join_phys_ranges(&mut phys_scratch);
                        if cand.phys_ranges.as_ref() != phys_scratch.as_slice() {
                            cand.phys_ranges = Arc::from(phys_scratch.as_slice());
                        }
                        if let Some(&(first_phys, _)) = cand.phys_ranges.first() {
                            self.candidates_by_first_phys
                                .entry(first_phys)
                                .or_default()
                                .push(idx);
                        }
                    } else {
                        cand.phys_ranges = Arc::from([]);
                    }
                }
                self.mip_candidates_by_first_phys.clear();
                for (idx, cand) in self.mip_chain_candidates.iter_mut().enumerate() {
                    phys_scratch.clear();
                    cand.first_slice_phys = bus
                        .resolve_gpu_physical_ranges(
                            cand.first_slice_va,
                            ByteLen::new(cand.first_slice_footprint),
                            &mut phys_scratch,
                        )
                        .ok()
                        .and_then(|()| phys_scratch.first().map(|&(p, _)| p));
                    if let Some(first_phys) = cand.first_slice_phys {
                        self.mip_candidates_by_first_phys
                            .entry(first_phys)
                            .or_default()
                            .push(idx);
                    }
                }
            }
            self.gmmu_gen = cur_gmmu_val;
            self.host_epoch = cur_host;
        }
        let mut resident_slots_changed = false;
        if any_cand_changed
            || self.topology_epoch != topology_epoch
            || self.land_epoch != land_epoch
            || ((!self.all_resident_dirty || self.skipped_stale_resident)
                && self.mirror_epoch != mirror_epoch)
        {
            resident_slots_changed = true;
            // Static TIC/TSC entries and watched textures are unchanged; re-resolve ONLY the
            // resident surface slots in O(resident_surfaces) instead of walking the full TIC pool.
            let mut new_resident_slots: Vec<CachedHeapResidentSlot> =
                Vec::with_capacity(self.resident_slots.len());
            let has_slot_bit = |bits: &[u64; HEAP_SLOT_BITSET_WORDS], slot: u32| -> bool {
                bits.get((slot >> 6) as usize)
                    .is_some_and(|w| (*w & (1u64 << (slot & 63))) != 0)
            };
            let mut new_skipped_stale = false;
            let mut new_all_resident_dirty = true;
            for snap in snapshots {
                let Some(&(first_phys, _)) = snap.key.phys_ranges.first() else {
                    continue;
                };
                let Some(indices) = self.candidates_by_first_phys.get(&first_phys) else {
                    continue;
                };
                for &cand_idx in indices {
                    let Some(cand) = self.resident_candidates.get(cand_idx) else {
                        continue;
                    };
                    if has_slot_bit(&self.scratch_resolved_slot_bits, cand.slot) {
                        continue;
                    }
                    match match_candidate_against_snapshot(cand, snap, bus) {
                        Some(Some(res_slot)) => {
                            if !snap.dirty_on_gpu {
                                new_all_resident_dirty = false;
                            }
                            let _ = mark_changed_tic(
                                &mut self.scratch_resolved_slot_bits,
                                res_slot.slot,
                            );
                            new_resident_slots.push(res_slot);
                        }
                        Some(None) => {
                            new_skipped_stale = true;
                        }
                        None => {}
                    }
                }
            }
            // Validate existing assembled cubemap / multi-mip slots and promote any newly-resident
            // mip-chain / cubemap candidates incrementally via `changed_tics`.
            let cur_tic_words = new_tic_words.as_ref().unwrap_or(&self.tic_words);
            let mut evicted_ok = true;
            let mut retained_mip_chains: Vec<CachedHeapMipChainSlot> =
                Vec::with_capacity(self.mip_chain_slots.len());
            if !self.mip_chain_slots.is_empty() {
                let mut snap_by_first: FxHashMap<u64, Vec<usize>> = FxHashMap::default();
                for (s_idx, snap) in snapshots.iter().enumerate() {
                    if let Some(&(fp, _)) = snap.key.phys_ranges.first() {
                        snap_by_first.entry(fp).or_default().push(s_idx);
                    }
                }
                for mc in std::mem::take(&mut self.mip_chain_slots) {
                    let mut all_slices_ok =
                        !has_slot_bit(&self.scratch_resolved_slot_bits, mc.slot);
                    if all_slices_ok {
                        for MipChainSlice {
                            surface: slice_key, ..
                        } in mc.mips.iter()
                        {
                            let Some(&(fp, _)) = slice_key.phys_ranges.first() else {
                                all_slices_ok = false;
                                break;
                            };
                            let found = snap_by_first.get(&fp).and_then(|idxs| {
                                idxs.iter()
                                    .filter_map(|&i| snapshots.get(i))
                                    .find(|s| s.key == *slice_key)
                            });
                            let Some(snap) = found else {
                                all_slices_ok = false;
                                break;
                            };
                            if !snap.dirty_on_gpu {
                                let clean_ok = !snap.page_stamps.is_empty()
                                    && bus.validate_gpu_page_epochs(&snap.page_stamps);
                                if !clean_ok {
                                    new_skipped_stale = true;
                                    all_slices_ok = false;
                                    break;
                                }
                                new_all_resident_dirty = false;
                            }
                        }
                    }
                    if all_slices_ok {
                        let _ = mark_changed_tic(&mut self.scratch_resolved_slot_bits, mc.slot);
                        retained_mip_chains.push(mc);
                    } else if mark_changed_tic(&mut self.scratch_changed_tic_bits, mc.slot) {
                        if let Some(&words) =
                            cur_tic_words.get(usize::try_from(mc.slot).unwrap_or(usize::MAX))
                        {
                            changed_tics.push((mc.slot, words));
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                evicted_ok = false;
                                break;
                            }
                        } else {
                            evicted_ok = false;
                            break;
                        }
                    }
                }
            }
            if evicted_ok && !self.mip_candidates_by_first_phys.is_empty() {
                for snap in snapshots {
                    let Some(&(first_phys, _)) = snap.key.phys_ranges.first() else {
                        continue;
                    };
                    let Some(indices) = self.mip_candidates_by_first_phys.get(&first_phys) else {
                        continue;
                    };
                    for &cand_idx in indices {
                        let Some(cand) = self.mip_chain_candidates.get(cand_idx) else {
                            continue;
                        };
                        if has_slot_bit(&self.scratch_resolved_slot_bits, cand.slot) {
                            continue;
                        }
                        if mark_changed_tic(&mut self.scratch_changed_tic_bits, cand.slot) {
                            if let Some(&words) =
                                cur_tic_words.get(usize::try_from(cand.slot).unwrap_or(usize::MAX))
                            {
                                changed_tics.push((cand.slot, words));
                                if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                    evicted_ok = false;
                                    break;
                                }
                            } else {
                                evicted_ok = false;
                                break;
                            }
                        }
                    }
                    if !evicted_ok {
                        break;
                    }
                }
            }
            // Any previously-resident heap slot that is no longer resident (evicted or stale)
            // is patched incrementally back to its static texture or null view instead of
            // discarding and rebuilding the entire TIC/TSC heap.
            if evicted_ok {
                for old in &self.resident_slots {
                    if !has_slot_bit(&self.scratch_resolved_slot_bits, old.slot)
                        && mark_changed_tic(&mut self.scratch_changed_tic_bits, old.slot)
                    {
                        if let Some(&words) =
                            cur_tic_words.get(usize::try_from(old.slot).unwrap_or(usize::MAX))
                        {
                            changed_tics.push((old.slot, words));
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                evicted_ok = false;
                                break;
                            }
                        } else {
                            evicted_ok = false;
                            break;
                        }
                    }
                }
            }
            for r in &new_resident_slots {
                if let Some(word) = self
                    .scratch_resolved_slot_bits
                    .get_mut((r.slot >> 6) as usize)
                {
                    *word = 0;
                }
            }
            for mc in &retained_mip_chains {
                if let Some(word) = self
                    .scratch_resolved_slot_bits
                    .get_mut((mc.slot >> 6) as usize)
                {
                    *word = 0;
                }
            }
            if !evicted_ok {
                clear_slot_bits_from_tics(&mut self.scratch_changed_tic_bits, &changed_tics);
                return HeapCacheOutcome::Miss(if self.topology_epoch == topology_epoch {
                    HeapMissReason::MirrorClean
                } else {
                    HeapMissReason::MirrorTopo
                });
            }
            self.resident_slots = new_resident_slots;
            self.mip_chain_slots = retained_mip_chains;
            self.refresh_has_crop_slots();
            self.topology_epoch = topology_epoch;
            self.land_epoch = land_epoch;
            self.mirror_epoch = mirror_epoch;
            self.all_resident_dirty = new_all_resident_dirty;
            self.skipped_stale_resident = new_skipped_stale;
        }
        if general_feedback
            && !resident_slots_changed
            && changed_tics.is_empty()
            && changed_tscs.is_empty()
        {
            if self.dirty_crop_slots.is_empty() && self.dirty_mip_chain_slots.is_empty() {
                return HeapCacheOutcome::HitNone;
            }
            // Only re-emit cropped or assembled mip-chain resident slots whose backing surface was
            // written since their last sync and is NOT currently an active render target (deferring
            // the copy until the pass writing that surface finishes).
            let mut crop_bindings: Vec<ResidentTexBinding> = Vec::new();
            let mut kept_dirty_crops = Vec::new();
            for idx in self.dirty_crop_slots.drain(..) {
                if let Some(r) = self.resident_slots.get_mut(idx) {
                    if ranges_overlap(&r.surface_key.phys_ranges, active_write_ranges) {
                        r.crop_dirty = true;
                        kept_dirty_crops.push(idx);
                    } else if r.crop_dirty {
                        r.crop_dirty = false;
                        crop_bindings.push(ResidentTexBinding {
                            stage: ShaderStage::Fragment,
                            slot: r.slot,
                            sampler: r.sampler,
                            source: ResidentTexSource::FeedbackCopy {
                                handle: r.handle,
                                surface_key: r.surface_key.clone(),
                                vk_format: r.vk_format,
                                aspect: r.aspect,
                                swizzle: r.swizzle,
                                copy_extent: r.copy_extent,
                            },
                            view_type: r.view_type,
                            sample_grid: None,
                        });
                    }
                }
            }
            self.dirty_crop_slots = kept_dirty_crops;
            let mut kept_dirty_mcs = Vec::new();
            for idx in self.dirty_mip_chain_slots.drain(..) {
                if let Some(mc) = self.mip_chain_slots.get_mut(idx) {
                    if mc
                        .mips
                        .iter()
                        .any(|s| ranges_overlap(&s.surface.phys_ranges, active_write_ranges))
                    {
                        mc.dirty = true;
                        kept_dirty_mcs.push(idx);
                    } else if mc.dirty {
                        mc.dirty = false;
                        crop_bindings.push(mc.to_binding());
                    }
                }
            }
            self.dirty_mip_chain_slots = kept_dirty_mcs;
            if crop_bindings.is_empty() {
                return HeapCacheOutcome::HitNone;
            }
            return HeapCacheOutcome::HitResidentOnly(crop_bindings);
        }
        self.dirty_crop_slots.clear();
        let mut bindings: Vec<ResidentTexBinding> = self
            .resident_slots
            .iter_mut()
            .enumerate()
            .map(|(idx, r)| {
                let overlaps_active =
                    ranges_overlap(&r.surface_key.phys_ranges, active_write_ranges);
                if r.copy_extent.is_some() {
                    r.crop_dirty = overlaps_active;
                    if overlaps_active {
                        self.dirty_crop_slots.push(idx);
                    }
                }
                let is_feedback = !general_feedback && overlaps_active;
                let source = if is_feedback || r.copy_extent.is_some() {
                    ResidentTexSource::FeedbackCopy {
                        handle: r.handle,
                        surface_key: r.surface_key.clone(),
                        vk_format: r.vk_format,
                        aspect: r.aspect,
                        swizzle: r.swizzle,
                        copy_extent: r.copy_extent,
                    }
                } else {
                    ResidentTexSource::Direct {
                        handle: r.handle,
                        surface_key: r.surface_key.clone(),
                        vk_format: r.vk_format,
                        aspect: r.aspect,
                        swizzle: r.swizzle,
                    }
                };
                ResidentTexBinding {
                    stage: ShaderStage::Fragment,
                    slot: r.slot,
                    sampler: r.sampler,
                    source,
                    view_type: r.view_type,
                    sample_grid: None,
                }
            })
            .collect();
        self.dirty_mip_chain_slots.clear();
        for (idx, mc) in self.mip_chain_slots.iter_mut().enumerate() {
            let overlaps_active = mc
                .mips
                .iter()
                .any(|s| ranges_overlap(&s.surface.phys_ranges, active_write_ranges));
            mc.dirty = overlaps_active;
            if overlaps_active {
                self.dirty_mip_chain_slots.push(idx);
            }
            bindings.push(mc.to_binding());
        }
        clear_slot_bits_from_tics(&mut self.scratch_changed_tic_bits, &changed_tics);
        if !changed_tics.is_empty() || !changed_tscs.is_empty() {
            return HeapCacheOutcome::IncrementalPatch(HeapIncrementalPatch {
                changed_tics,
                changed_tscs,
                new_tic_words,
                new_tsc_words,
                new_tic_epoch,
                new_tsc_epoch,
                new_global_epoch: cur_global,
                new_armed_epoch: cur_armed,
                resident: bindings,
                reprobed_unmapped,
            });
        }
        if bindings.is_empty() {
            return HeapCacheOutcome::HitNone;
        }
        HeapCacheOutcome::HitResidentOnly(bindings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::ResidentSurfaceLayout;

    fn one_level(phys_ranges: &[(u64, u64)], side: u32) -> MipChainSlice {
        MipChainSlice {
            surface: dummy_surface_key(phys_ranges),
            handle: None,
            layer: 0,
            mip: 0,
            width: side,
            height: side,
            converted: None,
        }
    }

    fn dummy_surface_key(phys_ranges: &[(u64, u64)]) -> ResidentSurfaceKey {
        ResidentSurfaceKey {
            phys_ranges: Arc::from(phys_ranges),
            width: 64,
            height: 64,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: ResidentSurfaceLayout::BlockLinear {
                block_height_log2: 4,
                block_depth_log2: 0,
            },
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: vk::Format::R8G8B8A8_UNORM,
            zeta_guest_format: None,
        }
    }

    fn make_test_heap(
        resident_slots: Vec<CachedHeapResidentSlot>,
        mip_chain_slots: Vec<CachedHeapMipChainSlot>,
    ) -> CachedBindlessHeapState {
        let mut heap = CachedBindlessHeapState {
            header_pool: Maxwell3dDescriptorPool {
                address: GpuVAddr::new(0x1000),
                limit: 16,
            },
            sampler_pool: Maxwell3dDescriptorPool {
                address: GpuVAddr::new(0x2000),
                limit: 16,
            },
            via_header_index: false,
            unmapped_tic_slots: Vec::new(),
            gmmu_gen: 1,
            host_epoch: Some(1),
            raw_gmmu_gen: Some(1),
            raw_host_epoch: Some(1),
            mirror_epoch: 1,
            topology_epoch: 1,
            land_epoch: 1,
            all_resident_dirty: true,
            skipped_stale_resident: false,
            tic_epoch: 1,
            tic_region_epochs: ArmedRegionEpochs::default(),
            tic_page_stamps: Arc::from([]),
            tic_armed_epoch: None,
            tic_checked_submit_seq: 0,
            tic_checked_global: None,
            tic_arm_retry_submit: 0,
            tic_raw_bytes: Vec::new(),
            tic_phys_addr: None,
            tsc_epoch: 1,
            tsc_region_epochs: ArmedRegionEpochs::default(),
            tsc_page_stamps: Arc::from([]),
            tsc_armed_epoch: None,
            tsc_checked_submit_seq: 0,
            tsc_checked_global: None,
            tsc_arm_retry_submit: 0,
            tsc_raw_bytes: Vec::new(),
            tsc_phys_addr: None,
            global_write_epoch: Some(1),
            armed_invalidation_epoch: Some(1),
            watched_armed_epoch: Some(1),
            watched_ranges: Vec::new(),
            watch_of_slot: FxHashMap::default(),
            unarmed_watch_indices: Vec::new(),
            watched_regions: Vec::new(),
            watched_region_map: FxHashMap::default(),
            resident_slots,
            mip_chain_slots,
            crop_slot_indices: Vec::new(),
            dirty_crop_slots: Vec::new(),
            dirty_mip_chain_slots: Vec::new(),
            crop_mip_intervals: Vec::new(),
            crop_mip_phys_min: u64::MAX,
            crop_mip_phys_max: 0,
            resident_candidates: Vec::new(),
            candidates_by_first_phys: FxHashMap::default(),
            mip_chain_candidates: Vec::new(),
            mip_candidates_by_first_phys: FxHashMap::default(),
            tic_words: Vec::new(),
            tsc_words: Vec::new(),
            texture_count: 0,
            skipped: 0,
            scratch_changed_tic_bits: Box::new([0u64; HEAP_SLOT_BITSET_WORDS]),
            scratch_resolved_slot_bits: Box::new([0u64; HEAP_SLOT_BITSET_WORDS]),
            scratch_pool_bytes: Vec::new(),
        };
        heap.refresh_has_crop_slots();
        heap
    }

    /// Guest memory whose pages count as written when their number is in `written`.
    struct PagesBus {
        region_epoch: u64,
        written: Vec<u64>,
    }

    impl viberden_gpu_core::maxwell::GpuMemoryReader for PagesBus {
        fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            dst.fill(0);
            Ok(())
        }
    }

    impl GpuMemoryBus for PagesBus {
        fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn physical_region_armed_invalidation_epoch(&self, _region: usize) -> Option<u64> {
            Some(self.region_epoch)
        }
        fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
            stamps
                .iter()
                .all(|(page, _)| !self.written.contains(&page.get()))
        }
    }

    fn pages(numbers: &[u64]) -> Arc<[(PageIndex, ContentEpoch)]> {
        numbers
            .iter()
            .map(|&page| (PageIndex::new(page), ContentEpoch::new(1)))
            .collect()
    }

    #[test]
    fn a_texture_read_again_is_watched_once_and_hides_no_write_to_its_neighbour() {
        let mut bus = PagesBus {
            region_epoch: 7,
            written: Vec::new(),
        };
        let watched = |slot, at: u64, stamps: &[u64]| {
            let stamps = pages(stamps);
            (slot, GpuVAddr::new(at), ByteLen::new(0x1000), 1, stamps)
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.watch(watched(3, 0x3000, &[3]), &bus);
        heap.watch(watched(4, 0x4000, &[4, 600]), &bus);
        bus.region_epoch = 8;
        for at in 5..100 {
            heap.watch(watched(3, at << 12, &[at]), &bus);
        }
        assert_eq!(heap.watched_ranges.len(), 2);
        assert_eq!(heap.watched_ranges[0].1.get(), 99 << 12);
        // The neighbour was compared at epoch 7 and not since.
        assert_eq!(heap.watched_regions, [(0, 7, vec![0, 1]), (1, 7, vec![1])]);

        // One whose pages could not be armed is asked for by its range, for as long as it is so.
        heap.watch(watched(4, 0x5000, &[]), &bus);
        heap.watch(watched(4, 0x6000, &[]), &bus);
        assert_eq!(heap.unarmed_watch_indices, [1]);
        assert_eq!(heap.armed_invalidation_epoch, None);
        heap.watch(watched(4, 0x6000, &[6]), &bus);
        assert_eq!(heap.unarmed_watch_indices, Vec::<usize>::new());
        assert_eq!(heap.watched_ranges[1].0, 4);
        heap.unwatch(4);
        heap.unwatch(12);
        assert_eq!(heap.watched_ranges[1].0, u32::MAX);
    }

    #[test]
    fn crop_mip_interval_index_marks_exact_overlapping_slots() {
        let crop_slot = CachedHeapResidentSlot {
            slot: 1,
            handle: None,
            surface_key: dummy_surface_key(&[(0x10_0000, 0x4000)]),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            copy_extent: Some((32, 32)),
            crop_dirty: false,
        };
        let non_crop_slot = CachedHeapResidentSlot {
            slot: 2,
            handle: None,
            surface_key: dummy_surface_key(&[(0x20_0000, 0x4000)]),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            copy_extent: None,
            crop_dirty: false,
        };
        // Wide interval [0x30_0000, 0x50_0000) precedes a narrower [0x35_0000, 0x36_0000) slice
        // to exercise `prefix_max_end` backward traversal when querying [0x45_0000, 0x46_0000).
        let mc_wide = CachedHeapMipChainSlot {
            slot: 10,
            mips: Arc::from([one_level(&[(0x30_0000, 0x20_0000)], 64)]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            dirty: false,
        };
        let mc_narrow = CachedHeapMipChainSlot {
            slot: 11,
            mips: Arc::from([one_level(&[(0x35_0000, 0x1_0000)], 32)]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            dirty: false,
        };
        let mut heap = make_test_heap(vec![crop_slot, non_crop_slot], vec![mc_wide, mc_narrow]);
        assert_eq!(heap.crop_slot_indices, vec![0]);
        assert_eq!(heap.crop_mip_phys_min, 0x10_0000);
        assert_eq!(heap.crop_mip_phys_max, 0x50_0000);

        // Disjoint writes (before min, in gap, at exact end, after max, empty) mark nothing.
        heap.mark_crop_dirty_for_ranges(&[
            (0x01_0000, 0x1000),
            (0x10_4000, 0x1000),
            (0x20_0000, 0x4000),
            (0x50_0000, 0x1000),
            (0x30_0000, 0),
        ]);
        assert_eq!(heap.dirty_crop_slots.len(), 0);
        assert_eq!(heap.dirty_mip_chain_slots.len(), 0);

        // Write hitting only the tail of `mc_wide` past `mc_narrow` must still mark `mc_wide`
        // via `prefix_max_end` and leave `mc_narrow` clean.
        heap.mark_crop_dirty_for_ranges(&[(0x45_0000, 0x1000)]);
        assert_eq!(heap.dirty_mip_chain_slots, vec![0]);
        assert!(heap.mip_chain_slots.first().is_some_and(|mc| mc.dirty));
        assert!(heap.mip_chain_slots.get(1).is_some_and(|mc| !mc.dirty));

        // Repeated write to the same range must not duplicate dirty indices.
        heap.mark_crop_dirty_for_ranges(&[(0x45_0000, 0x1000)]);
        assert_eq!(heap.dirty_mip_chain_slots, vec![0]);

        // Write overlapping the crop slot marks only the crop slot.
        heap.mark_crop_dirty_for_ranges(&[(0x10_3000, 0x2000)]);
        assert_eq!(heap.dirty_crop_slots, vec![0]);
        assert!(heap.resident_slots.first().is_some_and(|r| r.crop_dirty));
    }

    #[test]
    fn decoupled_armed_epochs_skip_armed_watches_when_unarmed_slot_present() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use viberden_gpu_core::maxwell::GpuMemoryReader;

        struct HeapWatchBus {
            global_ep: u64,
            armed_ep: u64,
            region_ep_0: u64,
            unarmed_reg_ep: u64,
            validate_calls: AtomicUsize,
        }
        impl GpuMemoryReader for HeapWatchBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for HeapWatchBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.region_ep_0)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                if gpu_va.get() == 0x5_0000 {
                    Some(self.unarmed_reg_ep)
                } else {
                    Some(self.region_ep_0)
                }
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
            fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                _stamps: &[(PageIndex, ContentEpoch)],
            ) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
        }

        let mut bus = HeapWatchBus {
            global_ep: 1,
            armed_ep: 1,
            region_ep_0: 1,
            unarmed_reg_ep: 1,
            validate_calls: AtomicUsize::new(0),
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.tic_page_stamps = Arc::from([(PageIndex::new(1), ContentEpoch::new(1))]);
        heap.tic_armed_epoch = Some(1);
        heap.tsc_page_stamps = Arc::from([(PageIndex::new(2), ContentEpoch::new(1))]);
        heap.tsc_armed_epoch = Some(1);
        // Simulate one unarmed slot disabling the whole-heap `armed_invalidation_epoch`.
        heap.armed_invalidation_epoch = None;
        heap.watched_armed_epoch = Some(1);
        heap.tic_words = vec![[1u32; 8]; 4];
        heap.watched_ranges = vec![
            (
                0,
                GpuVAddr::new(0x4_0000),
                ByteLen::new(0x1000),
                1,
                Arc::from([(PageIndex::new(4), ContentEpoch::new(1))]),
            ),
            (
                1,
                GpuVAddr::new(0x5_0000),
                ByteLen::new(0x1000),
                1,
                Arc::from([]),
            ),
        ];
        heap.watched_regions = vec![(0, 1, vec![0])];
        heap.watched_region_map.insert(0, 0);
        heap.unarmed_watch_indices = vec![1];

        // Global write + region 0 write (e.g. inline cbuf) without disarming armed pages:
        // must hit with ZERO `validate_gpu_page_epochs` calls on the armed watched texture!
        bus.global_ep = 2;
        bus.region_ep_0 = 2;
        let out = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &[],
            &[],
            true,
            0,
            &mut bus,
        );
        assert!(matches!(out, HeapCacheOutcome::HitNone));
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);

        // Changing the unarmed slot's region epoch must invalidate ONLY that slot via patch.
        bus.global_ep = 3;
        bus.unarmed_reg_ep = 2;
        let out2 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &[],
            &[],
            true,
            0,
            &mut bus,
        );
        match out2 {
            HeapCacheOutcome::IncrementalPatch(patch) => {
                assert_eq!(patch.changed_tics.len(), 1);
                assert_eq!(patch.changed_tics[0].0, 1);
            }
            _ => panic!("expected incremental patch for modified unarmed slot"),
        }
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test covering pure-map, unmap, and newly-mapped TIC paths"
    )]
    fn unmapped_tic_keeps_incremental_inval_and_probes_only_unmapped_slots() {
        use std::sync::atomic::AtomicUsize;

        struct UnmappedTicBus {
            raw_gmmu_gen: u64,
            inval_gmmu_gen: u64,
            slot1_mapped: bool,
            inval_va_start: u64,
            validate_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for UnmappedTicBus {
            fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for UnmappedTicBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(1)
            }
            fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(1)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(1)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.raw_gmmu_gen)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((self.inval_gmmu_gen, 1))
            }
            fn invalidated_ranges_since(
                &self,
                prev_gmmu_inval: u64,
                _prev_host_inval: u64,
                out_gpu_vas: &mut Vec<(u64, u64)>,
                _out_phys: &mut Vec<(u64, u64)>,
            ) -> bool {
                if self.inval_gmmu_gen > prev_gmmu_inval && self.inval_va_start != 0 {
                    out_gpu_vas.push((self.inval_va_start, 0x1000));
                }
                true
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                if gpu_va.get() == 0x20_0000 && !self.slot1_mapped {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
                }
                out.push((gpu_va.get(), len.get()));
                Ok(())
            }
            fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                _stamps: &[(PageIndex, ContentEpoch)],
            ) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
        }

        // Build a valid minimal Pitch 2D RGBA8 TIC header pointing at GPU VA 0x20_0000.
        let mut slot1_words = [0u32; 8];
        // word0: format = R8G8B8A8 (0x08), components = UNORM (2) * 4, swizzle = RGBA
        slot1_words[0] = 0x08
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        slot1_words[1] = 0x0020_0000; // address_low
        slot1_words[2] = 1 << 21; // header_version = Pitch (1)
        slot1_words[3] = 256 >> 5; // pitch_high (256 bytes)
        slot1_words[4] = 63; // width - 1
        slot1_words[5] = 63; // height - 1
        assert!(TicDescriptor::decode(slot1_words).is_ok());

        let mut bus = UnmappedTicBus {
            raw_gmmu_gen: 1,
            inval_gmmu_gen: 1,
            slot1_mapped: false,
            inval_va_start: 0,
            validate_calls: AtomicUsize::new(0),
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.tic_page_stamps = Arc::from([(PageIndex::new(1), ContentEpoch::new(1))]);
        heap.tic_armed_epoch = Some(1);
        heap.tsc_page_stamps = Arc::from([(PageIndex::new(2), ContentEpoch::new(1))]);
        heap.tsc_armed_epoch = Some(1);
        heap.tic_words = vec![[0u32; 8], slot1_words];
        heap.unmapped_tic_slots = vec![1];
        heap.watched_ranges = vec![(
            0,
            GpuVAddr::new(0x4_0000),
            ByteLen::new(0x1000),
            1,
            Arc::from([(PageIndex::new(4), ContentEpoch::new(1))]),
        )];
        heap.watched_regions = vec![(0, 1, vec![0])];
        heap.watched_region_map.insert(0, 0);

        // 1. Pure new map elsewhere: raw_gmmu_gen bumps, slot 1 still unmapped -> HitNone, 0 validates.
        bus.raw_gmmu_gen = 2;
        let out1 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &[],
            &[],
            true,
            0,
            &mut bus,
        );
        assert!(matches!(out1, HeapCacheOutcome::HitNone));
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
        assert_eq!(heap.unmapped_tic_slots, vec![1]);

        // 2. Unmap elsewhere (disjoint VA 0x90_0000): incremental_inval still runs with 0 validates on slot 0!
        bus.raw_gmmu_gen = 3;
        bus.inval_gmmu_gen = 2;
        bus.inval_va_start = 0x90_0000;
        let out2 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &[],
            &[],
            true,
            0,
            &mut bus,
        );
        assert!(matches!(out2, HeapCacheOutcome::HitNone));
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
        assert_eq!(heap.unmapped_tic_slots, vec![1]);

        // 3. Slot 1's backing VA is finally mapped: emits IncrementalPatch for ONLY slot 1!
        bus.raw_gmmu_gen = 4;
        bus.slot1_mapped = true;
        let out3 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &[],
            &[],
            true,
            0,
            &mut bus,
        );
        match out3 {
            HeapCacheOutcome::IncrementalPatch(patch) => {
                assert!(patch.reprobed_unmapped);
                assert_eq!(patch.changed_tics.len(), 1);
                assert_eq!(patch.changed_tics[0].0, 1);
            }
            _ => panic!("expected incremental patch for newly mapped TIC slot"),
        }
        assert_eq!(heap.unmapped_tic_slots, Vec::<u32>::new());
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies unarmed TIC same-submit skip, zero-copy bytes_equal_physical, arm_ro backoff, and cross-submit patch"
    )]
    fn unarmed_tic_pool_uses_same_submit_skip_zero_copy_phys_and_arm_backoff() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use viberden_gpu_core::maxwell::GpuMemoryReader;

        struct UnarmedTicBus {
            ram: Vec<u8>,
            tic_va: u64,
            global_ep: u64,
            region_ep: u64,
            read_gpu_calls: AtomicUsize,
            bytes_eq_calls: AtomicUsize,
            arm_calls: AtomicUsize,
        }
        impl GpuMemoryReader for UnarmedTicBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
                let off =
                    usize::try_from(gpu_va.get().saturating_sub(self.tic_va)).unwrap_or(usize::MAX);
                let src = self.ram.get(off..off.saturating_add(dst.len())).ok_or(
                    GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    },
                )?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
        impl GpuMemoryBus for UnarmedTicBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn arm_ro_gpu_range(
                &mut self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                self.arm_calls.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.region_ep)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = gpu_va.get().checked_sub(self.tic_va)?;
                (off.checked_add(len.get())? <= self.ram.len() as u64).then_some(off)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(phys).ok()?;
                let src = self.ram.get(off..off.checked_add(expected.len())?)?;
                Some(src == expected)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
        }

        let mut bus = UnarmedTicBus {
            ram: vec![0u8; 64],
            tic_va: 0x1000,
            global_ep: 1,
            region_ep: 1,
            read_gpu_calls: AtomicUsize::new(0),
            bytes_eq_calls: AtomicUsize::new(0),
            arm_calls: AtomicUsize::new(0),
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0x1000),
            limit: 1,
        };
        heap.sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0),
            limit: 0,
        };
        heap.armed_invalidation_epoch = None;
        heap.tic_words = vec![[0u32; 8]; 2];
        heap.tic_checked_submit_seq = 1;
        heap.tic_checked_global = Some(1);
        heap.tic_arm_retry_submit = 65;

        // 1. Same submit (submit_seq = 1) even after unrelated inline cbuf global bump:
        // zero `read_gpu`, zero `bytes_equal_physical`, zero `arm_ro_gpu_range`!
        bus.global_ep = 2;
        let out1 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &[],
            &[],
            true,
            1,
            &mut bus,
        );
        assert!(matches!(out1, HeapCacheOutcome::HitNone));
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 0);

        // 2. Next submit (submit_seq = 2) with unchanged DRAM: validates via zero-copy
        // `bytes_equal_physical` with ZERO `read_gpu` and ZERO `arm_ro` (still in backoff).
        let out2 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &[],
            &[],
            true,
            2,
            &mut bus,
        );
        assert!(matches!(out2, HeapCacheOutcome::HitNone));
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 0);

        // 3. After backoff expires (submit_seq = 65), probes `arm_ro_gpu_range` once and backs off again.
        let out3 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &[],
            &[],
            true,
            65,
            &mut bus,
        );
        assert!(matches!(out3, HeapCacheOutcome::HitNone));
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 1);
        assert_eq!(heap.tic_arm_retry_submit, 129);

        // 4. Next submit (submit_seq = 66) with modified slot 1: detects diff via
        // `bytes_equal_physical == Some(false)` and emits exact `IncrementalPatch`!
        bus.ram[32..36].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        let out4 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &[],
            &[],
            true,
            66,
            &mut bus,
        );
        match out4 {
            HeapCacheOutcome::IncrementalPatch(patch) => {
                assert_eq!(patch.changed_tics.len(), 1);
                assert_eq!(patch.changed_tics[0].0, 1);
                assert_eq!(patch.changed_tics[0].1[0], 0xDEAD_BEEF);
            }
            _ => panic!("expected incremental patch for modified unarmed TIC slot"),
        }
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 1);
    }
}
