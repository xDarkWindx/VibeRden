//! Buffer textures and images whose texels are in a buffer that the GPU keeps.
//!
//! Unreal Engine games fill such buffers in compute programs and read them in the next ones. Going
//! through guest memory, each of those would wait for the GPU to finish everything it has to do.

use viberden_gpu_core::maxwell::GpuMemoryBus;
use viberden_gpu_core::{GpuVAddrRange, KeplerComputeDispatchSnapshot};
use viberden_hw_spec::maxwell::{TicDescriptor, TicHeaderVersion};
use viberden_shader::ir::{StorageImageBinding, StorageImageDim, read_handle};
use viberden_shader::{MAX_SSBO_BIND_RANGE, ShaderStage};
use viberden_types::{ByteLen, GpuVAddr};

use super::compute_ssbos::BufferTexels;
use super::dirty_ssbo::DirtySsboIndex;
use super::tic::{decode_tic_metadata_with_format, tic_format_info};
use crate::kepler_compute_sink::{
    ComputeDeviceLimits, FetchedComputeSsbos, read_pool_descriptor_words, read_u32_from_cbufs,
    resolve_storage_image_slice_layout, storage_image_view_format, validate_storage_image_tic_view,
};
use crate::maxwell_3d::{TexelWindow, map_tic_format_to_vk};
use crate::resident_surfaces::DirtySurfaceIndex;

/// The part of guest memory that the buffer texture of `tic` shows, in texels of `texel_bytes`.
/// `None` for any other texture, and for one with pages that nothing backs.
pub(super) fn memory_of(tic: &TicDescriptor, texel_bytes: u32) -> Option<(u64, u64)> {
    let is_buffer = tic.header_version == TicHeaderVersion::OneDBuffer && !tic.is_sparse;
    let len = u64::from(tic.width.max(1)).checked_mul(u64::from(texel_bytes))?;
    (is_buffer && tic.address.get() != 0 && len <= MAX_SSBO_BIND_RANGE)
        .then_some((tic.address.get(), len))
}

/// The buffer images of a dispatch. One that is left out goes through guest memory, where an error
/// in it is reported.
pub(super) fn buffer_images<C: AsRef<[u8]>>(
    images: &[StorageImageBinding],
    cbufs: &[(ShaderStage, u32, C)],
    snapshot: &KeplerComputeDispatchSnapshot,
    limits: &ComputeDeviceLimits,
    bus: &mut dyn GpuMemoryBus,
) -> Vec<BufferTexels> {
    let buffers = images
        .iter()
        .filter(|img| img.dim == StorageImageDim::Buffer1D);
    buffers
        .filter_map(|img| {
            let slot = img.handle.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            let handle = read_handle(img.handle.cbuf_byte_offset, |offset| {
                read_u32_from_cbufs(cbufs, slot, offset)
            });
            let pool = snapshot.tex_header_pool;
            let words = handle.and_then(|handle| {
                read_pool_descriptor_words(pool.address, pool.limit, handle & 0x000F_FFFF, bus)
            });
            let words = words
                .ok()
                .filter(|words| !TicDescriptor::is_null_header(words))?;
            let tic = TicDescriptor::decode(words).ok()?;
            let format = map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).ok()?;
            let extended = limits.storage_image_extended_formats;
            let (_, texel_bytes) = storage_image_view_format(img.format, format, extended).ok()?;
            let (address, len) = memory_of(&tic, texel_bytes)?;
            Some(BufferTexels {
                binding: img.binding,
                address,
                len,
                writable: img.writable,
            })
        })
        .collect()
}

/// The guest memory of the images that a dispatch writes, without those `in_buffers`. `None` when
/// that of one of them cannot be told.
pub(super) fn written_images<C: AsRef<[u8]>>(
    images: &[StorageImageBinding],
    in_buffers: &[u32],
    cbufs: &[(ShaderStage, u32, C)],
    snapshot: &KeplerComputeDispatchSnapshot,
    limits: &ComputeDeviceLimits,
    bus: &mut dyn GpuMemoryBus,
) -> Option<Vec<GpuVAddrRange>> {
    let mut written = Vec::new();
    let elsewhere = images
        .iter()
        .filter(|img| img.writable && !in_buffers.contains(&img.binding));
    for img in elsewhere {
        let slot = img.handle.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
        let handle = read_handle(img.handle.cbuf_byte_offset, |offset| {
            read_u32_from_cbufs(cbufs, slot, offset)
        });
        let pool = snapshot.tex_header_pool;
        let index = handle.ok()? & 0x000F_FFFF;
        let words = read_pool_descriptor_words(pool.address, pool.limit, index, bus).ok()?;
        if TicDescriptor::is_null_header(&words) {
            continue;
        }
        let mut tic = TicDescriptor::decode(words).ok()?;
        let extended = limits.storage_image_extended_formats;
        if img.dim == StorageImageDim::Buffer1D {
            let format = map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).ok()?;
            let (_, texel_bytes) = storage_image_view_format(img.format, format, extended).ok()?;
            let (address, len) = memory_of(&tic, texel_bytes)?;
            written.push(GpuVAddrRange::new(GpuVAddr::new(address), ByteLen::new(len)).ok()?);
            continue;
        }
        // A storage image is one level of its texture.
        tic.res_max_mip_level = tic.res_min_mip_level.min(tic.max_mip_level);
        let texture = decode_tic_metadata_with_format(&tic).ok()?;
        validate_storage_image_tic_view(img.dim, &tic, &texture).ok()?;
        let (_, texel_bytes) =
            storage_image_view_format(img.format, texture.vk_format, extended).ok()?;
        let level = resolve_storage_image_slice_layout(img.dim, &tic, &texture, texel_bytes);
        written.append(&mut level.ok()?.slice_ranges);
    }
    Some(written)
}

/// Which of `texels` are in buffers that the GPU keeps, by binding. `None` when one of them shares
/// memory with something and no buffer can hold both: nothing keeps it, or no view, whose offset
/// is a multiple of `texel_align`, can start at the image.
pub(super) fn kept_bindings(
    texels: &[BufferTexels],
    texel_align: u64,
    fetched: &FetchedComputeSsbos,
) -> Option<Vec<u32>> {
    let mut kept = Vec::new();
    for wanted in texels {
        let alone = fetched
            .ssbos
            .iter()
            .any(|(binding, ..)| *binding == wanted.binding);
        let mut shared = fetched.shared_groups.iter().flat_map(|group| {
            let members = group.members.iter();
            members.map(|member| (group.resident, member))
        });
        let shared = shared.find(|(_, member)| member.1 == wanted.binding);
        if let Some((window, member)) = shared {
            let offset = window?.buf_offset.checked_add(member.2)?;
            if !offset.is_multiple_of(texel_align.max(1)) {
                return None;
            }
        }
        if alone || shared.is_some() {
            kept.push(wanted.binding);
        }
    }
    Some(kept)
}

/// The buffers that the GPU wrote and guest memory does not have yet.
pub(super) struct WrittenBuffers<'a> {
    pub(super) dirty_ssbos: &'a DirtySsboIndex,
    pub(super) dirty_surfaces: &'a DirtySurfaceIndex,
    /// Command stream position `P` (`first_op_seq < op_seq` is required to bind).
    pub(super) op_seq: u64,
    /// What the offset of a view of texels is a multiple of.
    pub(super) texel_align: u64,
}

impl WrittenBuffers<'_> {
    /// Where the texels of the buffer texture of `tic` are, `None` when guest memory has them.
    pub(super) fn texels(
        &mut self,
        tic: &TicDescriptor,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<TexelWindow> {
        let format = tic_format_info(tic.format).filter(|format| !format.is_compressed)?;
        let (address, len) = memory_of(tic, format.bytes_per_block)?;
        self.dirty_ssbos.lookup_written_buffer_window(
            address,
            len,
            self.texel_align,
            self.op_seq,
            self.dirty_surfaces,
            bus,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kepler_compute_sink::{ComputeSharedSsboGroup, ResidentSharedSsboMeta};

    #[test]
    fn an_image_that_shares_memory_with_what_no_window_holds_is_not_kept() {
        let texels = [3, 4].map(|binding| BufferTexels {
            binding,
            address: 0x1000,
            len: 64,
            writable: true,
        });
        let group = |resident| ComputeSharedSsboGroup {
            readback_binding: 3,
            writable: true,
            bytes: Vec::new(),
            resident,
            dirty_spans: Vec::new(),
            members: vec![(ShaderStage::Compute, 3, 0, 64)],
        };
        let mut fetched = FetchedComputeSsbos {
            ssbos: Vec::new(),
            shared_groups: vec![group(None)],
            writebacks: Vec::new(),
            ranges: Vec::new(),
            range_min_ends: Vec::new(),
            range_owners: Vec::new(),
        };
        assert_eq!(kept_bindings(&texels, 1, &fetched), None);
        fetched.shared_groups = vec![group(Some(ResidentSharedSsboMeta {
            content_id: 1,
            entry_base: 0x1000,
            buf_offset: 16,
            span_len: 64,
            sub_offset: 0,
        }))];
        assert_eq!(kept_bindings(&texels, 16, &fetched), Some(vec![3]));
        assert_eq!(kept_bindings(&texels, 32, &fetched), None);
    }
}
