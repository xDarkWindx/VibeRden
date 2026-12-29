//! Storage image bindings and their alias checks.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, NativeRootTables,
};
use viberden_hw_spec::maxwell::{TicDescriptor, TicHeaderVersion};
use viberden_shader::ShaderStage;
use viberden_types::ByteLen;

use super::cbufs::{read_cbuf_word, read_native_root_table_word, stage_const_buffers};
use super::ranges::{PhysRangeCache, gpu_ranges_alias};
use super::ssbos::{record_ssbo_alias_reject, reject_overlapping_writable_ssbos_diag};
use super::state::first_stage;
use super::surface_mirror::Surfaces;
use super::texture_watch::watch_before_read;
use super::tic::{
    DESCRIPTOR_BYTES, DecodedTexture2d, decode_tic_metadata_with_format,
    format_tic_unmapped_diagnostic, read_tic_texture_data_with_gob_swap_diag, tic_format_info,
};
use super::worker::{OptionalDrawStages, WorkerStorageImage};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX};
use crate::kepler_compute_sink::{
    StorageImageWriteback, resolve_storage_image_slice_layout, storage_image_view_format,
    validate_storage_image_tic_view, write_storage_image_readback_to_bus_with_gob_swap,
};
use crate::maxwell_3d::ResidentGraphicsStorageImageReq;
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    canonical_resident_color_format, join_phys_ranges, ranges_overlap,
};

type FetchedDrawStorageImages = (
    Vec<WorkerStorageImage>,
    Vec<StorageImageWriteback>,
    Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
);

#[derive(Default)]
pub(super) struct StageStorageImageAcc {
    pub(super) images: Vec<WorkerStorageImage>,
    writebacks: Vec<StorageImageWriteback>,
    ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "fetches graphics storage images with optional Ampere NativeRootTables and GOB swap"
)]
pub(super) fn fetch_stage_graphics_storage_images(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageStorageImageAcc,
) -> Result<(), GpuExecError> {
    fetch_stage_graphics_storage_images_diag(
        stage,
        bindings,
        stage_cbufs,
        native_root_tables,
        bindless_cb_slot,
        tic_pool,
        turing_gob_swap,
        true,
        bus,
        acc,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches graphics storage images with optional Ampere NativeRootTables, GOB swap, and diagnostics"
)]
fn fetch_stage_graphics_storage_images_diag(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageStorageImageAcc,
    mut last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    for img in bindings {
        if img.dim == viberden_shader::ir::StorageImageDim::Buffer1D {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format!(
                    "maxwell3d_storage_image_dim: unsupported Buffer1D storage image stage={stage:?} binding={}",
                    img.binding
                ));
            }
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_dim",
            });
        }
        let cb_slot = img.handle.cbuf_binding.unwrap_or(bindless_cb_slot);
        let handle = if NativeRootTables::is_bank(cb_slot) {
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_storage_image_cbuf_oob",
                )
            })?
        } else {
            let cb_slot_idx = usize::try_from(cb_slot)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob"))?;
            let cb = stage_cbufs.get(cb_slot_idx).and_then(|opt| *opt).ok_or(
                GpuExecError::InvalidSurface("maxwell3d_storage_image_unbound_cbuf"),
            )?;
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_cbuf_word(&cb, offset, "maxwell3d_storage_image_cbuf_oob", bus)
            })?
        };
        let tic_index = handle & 0x000F_FFFF;
        if tic_index > tic_pool.limit {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"));
        }
        let tic_va = tic_pool
            .address
            .checked_add(ByteLen::new(
                u64::from(tic_index).saturating_mul(DESCRIPTOR_BYTES),
            ))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"))?;
        let mut tic_raw = [0u8; 32];
        bus.read_gpu(tic_va, &mut tic_raw)?;
        let mut tic_words = [0u32; 8];
        for (dst, &chunk) in tic_words.iter_mut().zip(tic_raw.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(chunk);
        }
        let tic = TicDescriptor::decode(tic_words)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tic_descriptor"))?;
        if tic_format_info(tic.format).is_none_or(|i| i.is_compressed) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_compressed_unsupported",
            });
        }
        // Storage images only address the single bound mip level `res_min_mip_level`; clamp
        // `res_max_mip_level` when decoding so unused higher mip levels are neither read nor
        // faulted on while preserving `max_mip_level` for `layer_stride` and tile-height math.
        let mut slice_tic = tic;
        slice_tic.res_max_mip_level = slice_tic.res_min_mip_level.min(slice_tic.max_mip_level);
        let decoded = match read_tic_texture_data_with_gob_swap_diag(
            &slice_tic,
            turing_gob_swap,
            bus,
            last_err.as_deref_mut(),
        ) {
            Ok(d) => d,
            Err(err) => {
                if let GpuExecError::UnmappedGpuVa { gpu_va, len } = err
                    && let Some(slot) = last_err.as_deref_mut()
                {
                    *slot = Some(format_tic_unmapped_diagnostic(
                        "graphics_storage_image",
                        img.binding,
                        &tic,
                        gpu_va,
                        len,
                    ));
                }
                return Err(err);
            }
        };
        validate_storage_image_tic_view(img.dim, &tic, &decoded)?;
        let (storage_vk_format, bpp) = match storage_image_view_format(
            img.format,
            decoded.vk_format,
            extended_formats_supported,
        ) {
            Ok(b) => b,
            Err(err) => {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format!(
                        "{err:?}: stage={stage:?} shader_fmt={:?} vk_format={:?} tic_format=0x{:02x} binding={} extended_formats_supported={}",
                        img.format,
                        decoded.vk_format,
                        tic.format.raw(),
                        img.binding,
                        extended_formats_supported,
                    ));
                }
                return Err(err);
            }
        };
        let layout = resolve_storage_image_slice_layout(img.dim, &tic, &decoded, bpp)?;
        let slice_pixels = decoded
            .pixels
            .get(..layout.slice_byte_len)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_storage_image_overflow",
            ))?
            .to_vec();
        acc.ranges.extend(
            layout
                .slice_ranges
                .iter()
                .copied()
                .map(|r| (r, img.writable)),
        );
        if img.writable {
            acc.writebacks.push(StorageImageWriteback {
                binding: img.binding,
                tic,
                guest_va: layout.guest_va,
                layer_stride: layout.layer_stride,
                slice_footprint: layout.slice_footprint,
                width: layout.width,
                height: layout.height,
                depth: layout.depth,
                array_layers: layout.array_layers,
                bpp,
                block_height_log2: layout.block_height_log2,
                block_depth_log2: layout.block_depth_log2,
            });
        }
        acc.images.push(WorkerStorageImage {
            stage,
            binding: img.binding,
            target: layout.target,
            vk_format: storage_vk_format,
            width: layout.width,
            height: layout.height,
            depth: layout.depth,
            array_layers: layout.array_layers,
            writable: img.writable,
            pixels: slice_pixels,
        });
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn fetch_all_draw_storage_images(
    vs_imgs: &[viberden_shader::ir::StorageImageBinding],
    fs_imgs: &[viberden_shader::ir::StorageImageBinding],
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<FetchedDrawStorageImages, GpuExecError> {
    fetch_all_draw_storage_images_with_gob_swap(vs_imgs, fs_imgs, None, cmd, false, true, bus, None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument has a different owner"
)]
pub(super) fn fetch_all_draw_storage_images_with_gob_swap(
    vs_imgs: &[viberden_shader::ir::StorageImageBinding],
    fs_imgs: &[viberden_shader::ir::StorageImageBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    turing_gob_swap: bool,
    extended_formats_supported: bool,
    bus: &mut dyn GpuMemoryBus,
    mut last_err: Option<&mut Option<String>>,
) -> Result<FetchedDrawStorageImages, GpuExecError> {
    let mut acc = StageStorageImageAcc::default();
    let root_tables = cmd.native_root_tables.as_deref();
    fetch_stage_graphics_storage_images_diag(
        first_stage(cmd),
        vs_imgs,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        root_tables,
        cmd.bindless_texture_cb_slot,
        cmd.tic_pool,
        turing_gob_swap,
        extended_formats_supported,
        bus,
        &mut acc,
        last_err.as_deref_mut(),
    )?;
    if let Some(opt) = opt_stages {
        opt.try_for_each_stage(|stage, bg_stage, tr| {
            fetch_stage_graphics_storage_images_diag(
                stage,
                &tr.resources.storage_images,
                stage_const_buffers(cmd, bg_stage),
                root_tables,
                cmd.bindless_texture_cb_slot,
                cmd.tic_pool,
                turing_gob_swap,
                extended_formats_supported,
                bus,
                &mut acc,
                last_err.as_deref_mut(),
            )
        })?;
    }
    fetch_stage_graphics_storage_images_diag(
        ShaderStage::Fragment,
        fs_imgs,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        root_tables,
        cmd.bindless_texture_cb_slot,
        cmd.tic_pool,
        turing_gob_swap,
        extended_formats_supported,
        bus,
        &mut acc,
        last_err,
    )?;
    Ok((acc.images, acc.writebacks, acc.ranges))
}

#[derive(Default)]
pub(super) struct ResidentStorageImageAcc {
    pub(super) images: Vec<WorkerStorageImage>,
    pub(super) resident: Vec<ResidentGraphicsStorageImageReq>,
    pub(super) writebacks: Vec<StorageImageWriteback>,
    pub(super) ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "resolves graphics storage images, keeping 2D/Array2D mip-0 images resident in VRAM"
)]
pub(super) fn fetch_stage_graphics_storage_images_resident(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    turing_gob_swap: bool,
    extended_formats_supported: bool,
    allow_resident: bool,
    surfaces: Surfaces<'_, '_>,
    active_write_ranges: &[(u64, u64)],
    phys_range_cache: &mut PhysRangeCache,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut ResidentStorageImageAcc,
    mut last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    use viberden_shader::ir::StorageImageDim;
    for img in bindings {
        if img.dim == StorageImageDim::Buffer1D {
            if let Some(slot) = last_err.as_deref_mut() {
                *slot = Some(format!(
                    "maxwell3d_storage_image_dim: unsupported Buffer1D storage image stage={stage:?} binding={}",
                    img.binding
                ));
            }
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_dim",
            });
        }
        let cb_slot = img.handle.cbuf_binding.unwrap_or(bindless_cb_slot);
        let handle = if NativeRootTables::is_bank(cb_slot) {
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_native_root_table_word(
                    native_root_tables,
                    cb_slot,
                    offset,
                    "maxwell3d_storage_image_cbuf_oob",
                )
            })?
        } else {
            let cb_slot_idx = usize::try_from(cb_slot)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob"))?;
            let cb = stage_cbufs.get(cb_slot_idx).and_then(|opt| *opt).ok_or(
                GpuExecError::InvalidSurface("maxwell3d_storage_image_unbound_cbuf"),
            )?;
            viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_cbuf_word(&cb, offset, "maxwell3d_storage_image_cbuf_oob", bus)
            })?
        };
        let tic_index = handle & 0x000F_FFFF;
        if tic_index > tic_pool.limit {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"));
        }
        let tic_va = tic_pool
            .address
            .checked_add(ByteLen::new(
                u64::from(tic_index).saturating_mul(DESCRIPTOR_BYTES),
            ))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"))?;
        let mut tic_raw = [0u8; 32];
        bus.read_gpu(tic_va, &mut tic_raw)?;
        let mut tic_words = [0u32; 8];
        for (dst, &chunk) in tic_words.iter_mut().zip(tic_raw.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(chunk);
        }
        let tic = TicDescriptor::decode(tic_words)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tic_descriptor"))?;
        if tic_format_info(tic.format).is_none_or(|i| i.is_compressed) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_compressed_unsupported",
            });
        }
        let mut slice_tic = tic;
        slice_tic.res_max_mip_level = slice_tic.res_min_mip_level.min(slice_tic.max_mip_level);

        if allow_resident
            && matches!(img.dim, StorageImageDim::Dim2D | StorageImageDim::Array2D)
            && tic.res_min_mip_level == 0
            && let Ok(meta) = decode_tic_metadata_with_format(&slice_tic)
            && validate_storage_image_tic_view(img.dim, &tic, &meta).is_ok()
            && let Ok((storage_vk_format, bpp)) =
                storage_image_view_format(img.format, meta.vk_format, extended_formats_supported)
            && let Ok(layout) = resolve_storage_image_slice_layout(img.dim, &tic, &meta, bpp)
            && layout.depth == 1
            && layout.array_layers >= 1
        {
            let mut layer_phys_ranges: Vec<Vec<(u64, u64)>> =
                Vec::with_capacity(layout.slice_ranges.len());
            let mut all_phys: Vec<(u64, u64)> = Vec::new();
            let mut phys_ok = !layout.slice_ranges.is_empty();
            for &sr in &layout.slice_ranges {
                match phys_range_cache.resolve_slice(sr.gpu_va(), sr.len(), bus) {
                    Ok(pr) if !pr.is_empty() => {
                        all_phys.extend_from_slice(pr);
                        layer_phys_ranges.push(pr.to_vec());
                    }
                    _ => {
                        phys_ok = false;
                        break;
                    }
                }
            }
            if phys_ok && !all_phys.is_empty() {
                join_phys_ranges(&mut all_phys);
                let overlaps_active = ranges_overlap(&all_phys, active_write_ranges)
                    || acc
                        .resident
                        .iter()
                        .any(|other| ranges_overlap(&all_phys, &other.key.phys_ranges));
                if !overlaps_active {
                    let surf_layout = if tic.header_version == TicHeaderVersion::Pitch {
                        ResidentSurfaceLayout::Linear {
                            pitch_bytes: tic.pitch_bytes,
                        }
                    } else {
                        ResidentSurfaceLayout::BlockLinear {
                            block_height_log2: layout.block_height_log2,
                            block_depth_log2: layout.block_depth_log2,
                        }
                    };
                    let key = ResidentSurfaceKey {
                        phys_ranges: Arc::from(all_phys),
                        width: layout.width,
                        height: layout.height,
                        depth: 1,
                        is_3d: false,
                        array_layers: layout.array_layers,
                        bpp_bytes: bpp,
                        layout: surf_layout,
                        sample_count: Maxwell3dSampleCount::S1,
                        is_depth_stencil: false,
                        canonical_format: canonical_resident_color_format(storage_vk_format),
                        zeta_guest_format: None,
                    };
                    let snap = surfaces.get(&key);
                    let is_hit = snap.is_some_and(|s| {
                        s.dirty_on_gpu
                            || (!s.page_stamps.is_empty()
                                && (matches!(layout.slice_ranges.as_slice(), [slice]
                                    if s.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            slice.gpu_va(),
                                            slice.len(),
                                        ) == s.region_write_epoch)
                                    || layout.slice_ranges.iter().all(|sr| {
                                        bus.validate_gpu_page_epochs_for_range(
                                            sr.gpu_va(),
                                            sr.len(),
                                            &s.page_stamps,
                                        )
                                    })))
                    });
                    let mut page_stamps = super::worker::empty_page_stamps();
                    let (initial_pixels, region_write_epoch) = if is_hit {
                        (None, None)
                    } else {
                        let rwe = if img.writable {
                            None
                        } else {
                            let slices = layout.slice_ranges.iter();
                            let slices: Vec<_> = slices.map(|s| (s.gpu_va(), s.len())).collect();
                            let region_write_epoch;
                            (region_write_epoch, page_stamps) = watch_before_read(&slices, bus);
                            region_write_epoch
                        };
                        let decoded = read_tic_texture_data_with_gob_swap_diag(
                            &slice_tic,
                            turing_gob_swap,
                            bus,
                            last_err.as_deref_mut(),
                        )?;
                        let slice_pixels = decoded
                            .pixels
                            .get(..layout.slice_byte_len)
                            .ok_or(GpuExecError::InvalidSurface(
                                "maxwell3d_storage_image_overflow",
                            ))?
                            .to_vec();
                        (Some(slice_pixels), rwe)
                    };
                    let packing_meta = ResidentSurfacePackingMeta::Layers {
                        width: layout.width,
                        height: layout.height,
                        depth: 1,
                        array_layers: layout.array_layers,
                        bpp_bytes: bpp,
                        is_pitch: tic.header_version == TicHeaderVersion::Pitch,
                        pitch_bytes: tic.pitch_bytes,
                        block_height_log2: layout.block_height_log2,
                        block_depth_log2: layout.block_depth_log2,
                        layer_phys_ranges,
                    };
                    acc.ranges.extend(
                        layout
                            .slice_ranges
                            .iter()
                            .copied()
                            .map(|r| (r, img.writable)),
                    );
                    acc.resident.push(ResidentGraphicsStorageImageReq {
                        stage,
                        descriptor_binding: img.binding,
                        target: layout.target,
                        handle: snap.and_then(|s| s.handle),
                        key,
                        vk_format: storage_vk_format,
                        writable: img.writable,
                        initial_pixels,
                        packing_meta,
                        region_write_epoch,
                        page_stamps,
                    });
                    continue;
                }
            }
        }

        // Fallback to transient upload/readback path for non-resident bindings (3D, mip > 0, Verify, etc.).
        let mut tmp_acc = StageStorageImageAcc::default();
        fetch_stage_graphics_storage_images_diag(
            stage,
            std::slice::from_ref(img),
            stage_cbufs,
            native_root_tables,
            bindless_cb_slot,
            tic_pool,
            turing_gob_swap,
            extended_formats_supported,
            bus,
            &mut tmp_acc,
            last_err.as_deref_mut(),
        )?;
        acc.images.extend(tmp_acc.images);
        acc.writebacks.extend(tmp_acc.writebacks);
        acc.ranges.extend(tmp_acc.ranges);
    }
    Ok(())
}

#[cfg(test)]
#[cfg(test)]
pub(super) fn check_cross_class_storage_image_aliases(
    storage_img_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    ssbo_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    textures_2d: &[DecodedTexture2d],
    rts: &[Option<Maxwell3dRenderTarget>],
    active_zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
    alias_rejects: &mut u64,
) -> Result<(), GpuExecError> {
    check_cross_class_storage_image_aliases_with_extra_tex(
        storage_img_ranges,
        ssbo_ranges,
        textures_2d,
        &[],
        rts,
        active_zeta,
        bus,
        alias_rejects,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks cross-class storage image aliases against SSBOs, normal+resident textures, RTs, and ZETA"
)]
pub(super) fn check_cross_class_storage_image_aliases_with_extra_tex(
    storage_img_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    ssbo_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    textures_2d: &[DecodedTexture2d],
    extra_tex_ranges: &[viberden_gpu_core::GpuVAddrRange],
    rts: &[Option<Maxwell3dRenderTarget>],
    active_zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
    alias_rejects: &mut u64,
    mut last_err: Option<&mut Option<String>>,
) -> Result<(), GpuExecError> {
    if storage_img_ranges.is_empty() {
        return Ok(());
    }
    record_ssbo_alias_reject(
        reject_overlapping_writable_ssbos_diag(storage_img_ranges, bus, last_err.as_deref_mut()),
        alias_rejects,
    )?;
    let mut other_ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool, String)> = ssbo_ranges
        .iter()
        .map(|&(r, w)| (r, w, "ssbo".to_string()))
        .collect();
    for tex in textures_2d {
        if !tex.guest_ranges.is_empty() {
            other_ranges.extend(
                tex.guest_ranges
                    .iter()
                    .copied()
                    .map(|r| (r, false, "tex".to_string())),
            );
        } else if let Some(r) = tex.guest_range {
            other_ranges.push((r, false, "tex".to_string()));
        }
    }
    for &r in extra_tex_ranges {
        other_ranges.push((r, false, "resident_tex".to_string()));
    }
    for (slot, opt_rt) in rts.iter().enumerate() {
        if let Some(rt) = opt_rt {
            other_ranges.push((
                rt.range,
                true,
                format!(
                    "rt[{slot}]({}x{}x{} fmt=0x{:x} vol={})",
                    rt.width, rt.height, rt.depth, rt.format, rt.is_volume
                ),
            ));
        }
    }
    if let Some(z) = active_zeta {
        other_ranges.push((
            z.range,
            true,
            format!(
                "zeta({}x{}x{} fmt=0x{:x})",
                z.width, z.height, z.depth, z.format
            ),
        ));
    }
    for &(img_r, img_w) in storage_img_ranges {
        for (other_r, other_w, other_kind) in &other_ranges {
            if (img_w || *other_w) && gpu_ranges_alias(img_r, *other_r, bus)? {
                if let Some(slot) = last_err.as_deref_mut() {
                    *slot = Some(format!(
                        "maxwell3d_ssbo_overlapping_writable_alias: storage_image=0x{:x}+0x{:x} (writable={}) aliases {}=0x{:x}+0x{:x} (writable={})",
                        img_r.gpu_va().get(),
                        img_r.len().get(),
                        img_w,
                        other_kind,
                        other_r.gpu_va().get(),
                        other_r.len().get(),
                        other_w,
                    ));
                }
                return record_ssbo_alias_reject(
                    Err(GpuExecError::UnsupportedOp {
                        op: "maxwell3d_ssbo_overlapping_writable_alias",
                    }),
                    alias_rejects,
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn write_storage_image_readbacks_to_bus(
    writebacks: &[StorageImageWriteback],
    readbacks: &[(u32, Vec<u8>)],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_storage_image_readbacks_to_bus_gob_swap(writebacks, readbacks, false, bus)
}

pub(super) fn write_storage_image_readbacks_to_bus_gob_swap(
    writebacks: &[StorageImageWriteback],
    readbacks: &[(u32, Vec<u8>)],
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    for (binding, pixels) in readbacks {
        if let Some(wb) = writebacks.iter().find(|e| e.binding == *binding) {
            write_storage_image_readback_to_bus_with_gob_swap(wb, pixels, turing_gob_swap, bus)?;
        }
    }
    Ok(())
}

/// Resolves the physical memory ranges written by all writable graphics storage image bindings
/// across all stages of `cmd` without reading texel contents.
///
/// Returns `true` if every writable binding either had a null TIC header or resolved cleanly into
/// `out_phys`; returns `false` if any writable binding could not be decoded or resolved so the
/// caller falls back to `UnknownWriteSrc::DrawStorageImg`.
#[expect(
    clippy::too_many_arguments,
    reason = "reuses per-stage bindings, draw snapshot, extended-formats capability, and range cache"
)]
pub(super) fn resolve_graphics_written_storage_images_phys(
    vs_imgs: &[viberden_shader::ir::StorageImageBinding],
    fs_imgs: &[viberden_shader::ir::StorageImageBinding],
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    extended_formats_supported: bool,
    phys_range_cache: &mut PhysRangeCache,
    bus: &mut dyn GpuMemoryBus,
    out_phys: &mut Vec<(u64, u64)>,
) -> bool {
    use viberden_shader::ir::StorageImageDim;
    use viberden_types::GpuVAddr;
    let resolve_stage = |bindings: &[viberden_shader::ir::StorageImageBinding],
                         bg_stage: usize,
                         phys_range_cache: &mut PhysRangeCache,
                         bus: &mut dyn GpuMemoryBus,
                         out_phys: &mut Vec<(u64, u64)>|
     -> bool {
        let root_tables = cmd.native_root_tables.as_deref();
        let stage_cbufs = stage_const_buffers(cmd, bg_stage);
        let tic_pool = cmd.tic_pool;
        for img in bindings.iter().filter(|si| si.writable) {
            let cb_slot = img.handle.cbuf_binding.unwrap_or(cmd.bindless_texture_cb_slot);
            let handle = if NativeRootTables::is_bank(cb_slot) {
                viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                    read_native_root_table_word(
                        root_tables,
                        cb_slot,
                        offset,
                        "maxwell3d_storage_image_cbuf_oob",
                    )
                })
            } else {
                let Ok(cb_slot_idx) = usize::try_from(cb_slot) else {
                    return false;
                };
                let Some(cb) = stage_cbufs.get(cb_slot_idx).and_then(|opt| *opt) else {
                    return false;
                };
                viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
                    read_cbuf_word(&cb, offset, "maxwell3d_storage_image_cbuf_oob", bus)
                })
            };
            let Ok(handle) = handle else {
                return false;
            };
            let tic_index = handle & 0x000F_FFFF;
            if tic_index > tic_pool.limit {
                return false;
            }
            let Some(tic_va) = tic_pool.address.checked_add(ByteLen::new(
                u64::from(tic_index).saturating_mul(DESCRIPTOR_BYTES),
            )) else {
                return false;
            };
            let mut tic_raw = [0u8; 32];
            if bus.read_gpu(tic_va, &mut tic_raw).is_err() {
                return false;
            }
            let mut tic_words = [0u32; 8];
            for (dst, &chunk) in tic_words.iter_mut().zip(tic_raw.as_chunks::<4>().0) {
                *dst = u32::from_le_bytes(chunk);
            }
            if TicDescriptor::is_null_header(&tic_words) {
                continue;
            }
            let Ok(tic) = TicDescriptor::decode(tic_words) else {
                return false;
            };
            if img.dim == StorageImageDim::Buffer1D {
                let Ok(format) = crate::maxwell_3d::map_tic_format_to_vk(
                    tic.format,
                    tic.component_types,
                    tic.srgb,
                ) else {
                    return false;
                };
                let Ok((_, texel_bytes)) =
                    storage_image_view_format(img.format, format, extended_formats_supported)
                else {
                    return false;
                };
                let Some((addr, len)) = super::texel_windows::memory_of(&tic, texel_bytes) else {
                    return false;
                };
                let Ok(phys) =
                    phys_range_cache.resolve_slice(GpuVAddr::new(addr), ByteLen::new(len), bus)
                else {
                    return false;
                };
                out_phys.extend_from_slice(phys);
                continue;
            }
            let mut slice_tic = tic;
            slice_tic.res_max_mip_level = tic.res_min_mip_level.min(tic.max_mip_level);
            let Ok(meta) = decode_tic_metadata_with_format(&slice_tic) else {
                return false;
            };
            if validate_storage_image_tic_view(img.dim, &tic, &meta).is_err() {
                return false;
            }
            let Ok((_, bpp)) =
                storage_image_view_format(img.format, meta.vk_format, extended_formats_supported)
            else {
                return false;
            };
            let Ok(layout) = resolve_storage_image_slice_layout(img.dim, &tic, &meta, bpp) else {
                return false;
            };
            if layout.slice_ranges.is_empty() {
                return false;
            }
            for &sr in &layout.slice_ranges {
                let Ok(phys) = phys_range_cache.resolve_slice(sr.gpu_va(), sr.len(), bus) else {
                    return false;
                };
                out_phys.extend_from_slice(phys);
            }
        }
        true
    };
    if !resolve_stage(vs_imgs, BIND_GROUP_STAGE_VERTEX, phys_range_cache, bus, out_phys) {
        return false;
    }
    if let Some(opt) = opt_stages {
        let mut ok = true;
        let _ = opt.try_for_each_stage(|_stage, bg_stage, tr| {
            if !resolve_stage(
                &tr.resources.storage_images,
                bg_stage,
                phys_range_cache,
                bus,
                out_phys,
            ) {
                ok = false;
            }
            Ok(())
        });
        if !ok {
            return false;
        }
    }
    if !resolve_stage(
        fs_imgs,
        BIND_GROUP_STAGE_FRAGMENT,
        phys_range_cache,
        bus,
        out_phys,
    ) {
        return false;
    }
    true
}
