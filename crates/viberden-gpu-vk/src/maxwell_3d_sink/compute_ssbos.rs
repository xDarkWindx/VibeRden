//! Storage buffers of a compute dispatch, resolved to the cached windows that hold them.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_shader::{ShaderStage, SsboBinding};
use viberden_types::{ByteLen, GpuVAddr};

static CP_SSBO_DIAG_LOCATE_NS: AtomicU64 = AtomicU64::new(0);
static CP_SSBO_DIAG_PROBE_NS: AtomicU64 = AtomicU64::new(0);
static CP_SSBO_DIAG_COALESCE_NS: AtomicU64 = AtomicU64::new(0);
static CP_SSBO_DIAG_TEXELS_NS: AtomicU64 = AtomicU64::new(0);
static CP_SSBO_DIAG_RETRIES: AtomicU64 = AtomicU64::new(0);
static CP_SSBO_DIAG_OVERLAP: AtomicU64 = AtomicU64::new(0);
static CP_SSBO_DIAG_PROBES: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
#[inline]
pub(super) fn add_cp_ssbo_texels_ns(ns: u64) {
    CP_SSBO_DIAG_TEXELS_NS.fetch_add(ns, Ordering::Relaxed);
}

/// Returns `(texels_ns, locate_ns, probe_ns, coalesce_ns, retries, overlap_clusters, probes)`.
#[must_use]
pub fn global_cp_ssbo_diag() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        CP_SSBO_DIAG_TEXELS_NS.load(Ordering::Relaxed),
        CP_SSBO_DIAG_LOCATE_NS.load(Ordering::Relaxed),
        CP_SSBO_DIAG_PROBE_NS.load(Ordering::Relaxed),
        CP_SSBO_DIAG_COALESCE_NS.load(Ordering::Relaxed),
        CP_SSBO_DIAG_RETRIES.load(Ordering::Relaxed),
        CP_SSBO_DIAG_OVERLAP.load(Ordering::Relaxed),
        CP_SSBO_DIAG_PROBES.load(Ordering::Relaxed),
    )
}

use super::pointer_tables::TableMemories;
use super::ssbo_cache::{BindingReach, SsboContentCache, SsboEpochSnapshot};
use super::ssbos::{
    LocatedSsbo, SsboWritebackEntry, StageSsboAcc, locate_ssbo, mapped_or_null,
    probe_sparse_pointer_table_ssbo,
};
use crate::kepler_compute_sink::{
    FetchedComputeSsbos, coalesce_overlapping_compute_ssbos_resident,
};
use crate::maxwell_3d::Vk3dPerfAtomics;
use crate::resident_surfaces::DirtySurfaceIndex;

const SIZE_OVERFLOW: GpuExecError = GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow");

/// Passes beyond one for each buffer. The guest maps memory while the dispatch is prepared, and
/// that too replaces windows; the limit only keeps a defect from becoming an endless loop.
const SPARE_PASSES: usize = 8;

/// A window that the dispatch writes: `(binding, window base, content id, offset, written bytes, bounded)`.
pub(super) type WrittenWindow = (u32, u64, u64, usize, usize, bool);

/// Guest memory that a dispatch reads or writes as the texels of a buffer image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BufferTexels {
    pub(super) binding: u32,
    pub(super) address: u64,
    pub(super) len: u64,
    pub(super) writable: bool,
}

/// What a dispatch says about its storage buffers.
pub(super) struct DispatchSsbos<'a, C> {
    pub(super) bindings: &'a [SsboBinding],
    /// Buffer images, which join the storage buffers under their own binding.
    pub(super) texels: &'a [BufferTexels],
    /// What the offset of a view of texels is a multiple of.
    pub(super) texel_align: u64,
    pub(super) cbufs: &'a [(ShaderStage, u32, C)],
    pub(super) cta_thread_dim: [u32; 3],
    pub(super) cta_raster_dim: Option<[u32; 3]>,
    pub(super) align: u32,
}

/// Where the storage buffers of a dispatch are looked up.
pub(super) struct SsboLookup<'a> {
    pub(super) cache: &'a mut SsboContentCache,
    pub(super) dirty_surfaces: &'a DirtySurfaceIndex,
    pub(super) perf: &'a Vk3dPerfAtomics,
    pub(super) last_err: &'a mut Option<String>,
}

impl<C: AsRef<[u8]>> DispatchSsbos<'_, C> {
    /// Resolves every buffer to the window that holds it and merges those that overlap. Returns
    /// them with the number of bytes they cover, and lists the written windows in `written`.
    ///
    /// Resolving a buffer may replace the window of an earlier one, so it starts over until no
    /// buffer it names was replaced.
    pub(super) fn resolve(
        &self,
        lookup: &mut SsboLookup<'_>,
        bus: &mut dyn GpuMemoryBus,
        acc: &mut StageSsboAcc,
        mut out_ssbos: Vec<(u32, super::ssbos::SsboBytes, bool)>,
        mut out_owners: Vec<super::SsboRangeOwner>,
        written: &mut Vec<WrittenWindow>,
    ) -> Result<(FetchedComputeSsbos, u64), GpuExecError> {
        let buffers = self.bindings.len().saturating_add(self.texels.len());
        for pass in 0..buffers.saturating_add(SPARE_PASSES) {
            if pass > 0 {
                CP_SSBO_DIAG_RETRIES.fetch_add(1, Ordering::Relaxed);
            }
            acc.clear();
            written.clear();
            let ssbo_epochs = self.look_up(lookup, bus, acc, written, pass > 0)?;
            let bytes = acc.probed_bytes;
            let t_coal = lookup.perf.timing_enabled().then(Instant::now);
            let mut fetched = coalesce_overlapping_compute_ssbos_resident(
                acc,
                std::mem::take(&mut out_ssbos),
                std::mem::take(&mut out_owners),
                bus,
                Some(&mut *lookup.cache),
                u64::from(self.align),
                ssbo_epochs,
                Some(lookup.dirty_surfaces),
                Some(lookup.perf),
                Some(&mut *lookup.last_err),
            )?;
            if let Some(t) = t_coal {
                CP_SSBO_DIAG_COALESCE_NS.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            if !fetched.shared_groups.is_empty() {
                CP_SSBO_DIAG_OVERLAP.fetch_add(1, Ordering::Relaxed);
            }
            let named = fetched.ssbos.iter().map(|(_, bytes, _)| bytes.content_id);
            let groups = fetched.shared_groups.iter().filter_map(|g| g.resident);
            if !lookup
                .cache
                .any_retired(named.chain(groups.map(|window| window.content_id)))
            {
                self.find_first_texels(&mut fetched)?;
                return Ok((fetched, bytes));
            }
            out_ssbos = fetched.ssbos;
            out_owners = fetched.range_owners;
            if acc.ranges.capacity() == 0 {
                acc.ranges = fetched.ranges;
            }
            if acc.min_ends.capacity() == 0 {
                acc.min_ends = fetched.range_min_ends;
            }
            if acc.writebacks.capacity() == 0 {
                acc.writebacks = fetched.writebacks;
            }
        }
        Err(GpuExecError::InvalidSurface(
            "compute_ssbo_windows_unsettled",
        ))
    }

    fn look_up(
        &self,
        lookup: &mut SsboLookup<'_>,
        bus: &mut dyn GpuMemoryBus,
        acc: &mut StageSsboAcc,
        written: &mut Vec<WrittenWindow>,
        sync_landed: bool,
    ) -> Result<Option<SsboEpochSnapshot>, GpuExecError> {
        let align_mask = u64::from(self.align).saturating_sub(1);
        let mut tables = TableMemories::default();
        let mut cached_cb_slot: Option<(u32, &[u8])> = None;
        if self.bindings.is_empty() && self.texels.is_empty() {
            return Ok(None);
        }
        if sync_landed || lookup.cache.dirty_ssbos.has_pending_syncs() {
            lookup.cache.sync_landed_ssbos(bus);
        }
        let timing_on = lookup.perf.timing_enabled();
        let mut fast_ep = (!self.bindings.is_empty()).then(|| bus.bus_epoch_snapshot(false));
        let mut has_pending_syncs = lookup.cache.dirty_ssbos.has_pending_syncs();
        let maybe_overlays = lookup
            .cache
            .dirty_ssbos
            .has_pending_overlays
            .load(Ordering::Acquire);
        let mut cur_dirty_ssbo_land_gen = lookup.cache.dirty_ssbos.land_gen();
        let mut validated_mask: u16 = 0;
        let mut eff_epochs: Option<(Option<u64>, Option<u64>)> = None;
        let mut fast_hits: u64 = 0;
        let mut ssbo_epochs: Option<SsboEpochSnapshot> = None;
        let mut probes_done = 0_u64;
        for ssbo in self.bindings {
            let cbuf_bytes = match cached_cb_slot {
                Some((s, bytes)) if s == ssbo.cbuf_binding => bytes,
                _ => {
                    let found = self
                        .cbufs
                        .iter()
                        .find(|(st, slot, _)| {
                            *st == ShaderStage::Compute && *slot == ssbo.cbuf_binding
                        })
                        .map(|(_, _, data)| data.as_ref())
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_ssbo_cbuf"))?;
                    cached_cb_slot = Some((ssbo.cbuf_binding, found));
                    found
                }
            };
            let align = u64::from(self.align);
            let known = lookup.cache.known_pointers.as_mut();
            let tables = &mut tables;
            let t_loc = timing_on.then(Instant::now);
            let located = locate_ssbo(ssbo, self.bindings, cbuf_bytes, align, tables, known, bus);
            if let Some(t) = t_loc {
                CP_SSBO_DIAG_LOCATE_NS.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            let buffer = match located? {
                LocatedSsbo::Guest(buffer) => buffer,
                LocatedSsbo::Null => {
                    acc.push_null(ShaderStage::Compute, ssbo);
                    continue;
                }
                LocatedSsbo::Own(bytes) => {
                    let own = (ShaderStage::Compute, ssbo.binding, bytes.into());
                    acc.null_slices.push(own);
                    continue;
                }
            };
            let guest_va = buffer.address;
            let aligned_base = guest_va & !align_mask;
            let sub_offset = guest_va & align_mask;
            let min_bytes = buffer
                .reached
                .checked_add(sub_offset)
                .ok_or(SIZE_OVERFLOW)?
                .max(4);
            let min_aligned = (min_bytes.saturating_add(3)) & !3;
            let is_sparse_table = matches!(
                viberden_shader::PointerTable::unpack(ssbo.cbuf_byte_offset),
                Some((_, viberden_shader::TablePart::Memory))
            );
            let reach = buffer.reach(sub_offset, min_bytes);
            let t_prb = timing_on.then(Instant::now);
            let fast_resolved = if !is_sparse_table
                && let Some(ep) = fast_ep
                && let (Some(gmmu_raw), Some(armed)) = (ep.gmmu_raw, ep.armed)
            {
                lookup.cache.resolve_compute_window_binding(
                    &mut validated_mask,
                    aligned_base,
                    min_aligned,
                    reach,
                    u64::from(self.align),
                    ssbo.writable,
                    gmmu_raw,
                    ep.host_raw,
                    armed,
                    ep.global,
                    ep.non_inline,
                    has_pending_syncs,
                    maybe_overlays,
                    cur_dirty_ssbo_land_gen,
                    Some(lookup.dirty_surfaces),
                    &mut eff_epochs,
                    bus,
                )
            } else {
                None
            };
            let probed = if let Some(pair) = fast_resolved {
                fast_hits = fast_hits.saturating_add(1);
                Ok(pair)
            } else {
                let misses_before = lookup.cache.misses;
                let ep_snap = *ssbo_epochs
                    .get_or_insert_with(|| SsboEpochSnapshot::capture(bus, &lookup.cache.dirty_ssbos));
                let res = lookup
                    .cache
                    .get_or_probe_for_access_with_epochs_maybe_sparse(
                        aligned_base,
                        reach,
                        u64::from(self.align),
                        ssbo.writable,
                        Some(ep_snap),
                        Some(lookup.dirty_surfaces),
                        Some(lookup.perf),
                        is_sparse_table,
                        bus,
                    );
                if lookup.cache.misses != misses_before {
                    ssbo_epochs = Some(SsboEpochSnapshot::capture(bus, &lookup.cache.dirty_ssbos));
                    fast_ep = Some(bus.bus_epoch_snapshot(false));
                    has_pending_syncs = lookup.cache.dirty_ssbos.has_pending_syncs();
                    cur_dirty_ssbo_land_gen = lookup.cache.dirty_ssbos.land_gen();
                    eff_epochs = None;
                    validated_mask = 0;
                }
                res
            };
            if let Some(t) = t_prb {
                CP_SSBO_DIAG_PROBE_NS.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            probes_done = probes_done.saturating_add(1);
            let probed = match probed {
                Err(GpuExecError::UnmappedGpuVa { .. }) if is_sparse_table => {
                    probe_sparse_pointer_table_ssbo(aligned_base, min_aligned, bus)
                        .map(|bytes| (bytes, false))
                }
                other => other,
            };
            let Some((mut bytes, cap_hit)) =
                mapped_or_null(probed, ssbo, aligned_base, bus, Some(lookup.perf))?
            else {
                acc.push_null(ShaderStage::Compute, ssbo);
                continue;
            };
            let cut = buffer.cut_at_declared_size(sub_offset, min_aligned, &mut bytes);
            acc.any_cap_hit |= cap_hit && !cut;
            let phys_len = u64::try_from(bytes.len()).map_err(|_| SIZE_OVERFLOW)?;
            acc.probed_bytes = acc.probed_bytes.saturating_add(phys_len);
            let phys_range =
                GpuVAddrRange::new(GpuVAddr::new(aligned_base), ByteLen::new(phys_len))
                    .map_err(|_| SIZE_OVERFLOW)?;
            acc.ranges.push((phys_range, ssbo.writable));
            acc.min_ends
                .push(aligned_base.saturating_add(min_aligned.min(phys_len)));
            if ssbo.writable {
                let sub_usize = usize::try_from(sub_offset).map_err(|_| SIZE_OVERFLOW)?;
                let logical_avail = phys_len.saturating_sub(sub_offset);
                let resolved_extent = ssbo
                    .write_extent
                    .resolve_bytes(self.cta_thread_dim, self.cta_raster_dim);
                let write_bounded = resolved_extent.is_some();
                let proven_len =
                    resolved_extent.map_or(logical_avail, |reach| reach.min(logical_avail));
                acc.dirty_spans
                    .push((guest_va, guest_va.saturating_add(proven_len)));
                let upload_logical = if bytes.content_id == 0 {
                    bytes.get(sub_usize..).ok_or(SIZE_OVERFLOW)?.to_vec()
                } else {
                    let window = (
                        ssbo.binding,
                        aligned_base.saturating_sub(bytes.offset as u64),
                        bytes.content_id,
                        sub_usize,
                        usize::try_from(proven_len).map_err(|_| SIZE_OVERFLOW)?,
                        write_bounded,
                    );
                    if let Some(slot) = written.iter_mut().find(|w| w.0 == ssbo.binding) {
                        *slot = window;
                    } else {
                        written.push(window);
                    }
                    Vec::new()
                };
                acc.writebacks.push(SsboWritebackEntry {
                    binding: ssbo.binding,
                    guest_va: GpuVAddr::new(guest_va),
                    sub_offset: sub_usize,
                    upload_logical,
                });
            } else {
                acc.dirty_spans.push((0, 0));
            }
            acc.slices.push((ShaderStage::Compute, ssbo.binding, bytes));
        }
        if fast_hits > 0 {
            lookup
                .cache
                .note_compute_window_hit(validated_mask, fast_hits, Some(lookup.perf));
        }
        if probes_done > 0 {
            CP_SSBO_DIAG_PROBES.fetch_add(probes_done, Ordering::Relaxed);
        }
        if !self.texels.is_empty() {
            let t_tex = timing_on.then(Instant::now);
            for texels in self.texels {
                self.look_up_texels(texels, lookup, bus, acc, written)?;
            }
            if let Some(t) = t_tex {
                CP_SSBO_DIAG_TEXELS_NS.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
        }
        Ok(ssbo_epochs)
    }

    /// How far into the window of a storage buffer the texels start. Windows start where such a
    /// buffer can, so that the image shares one with the buffers that overlap it.
    fn bytes_before(&self, texels: &BufferTexels) -> u64 {
        texels.address & u64::from(self.align).saturating_sub(1)
    }

    /// Moves the start of every buffer image in `fetched` from its window to its first texel.
    fn find_first_texels(&self, fetched: &mut FetchedComputeSsbos) -> Result<(), GpuExecError> {
        for texels in self.texels {
            let into = self.bytes_before(texels);
            let of_image = |binding: u32| binding == texels.binding;
            for (_, bytes, _) in fetched.ssbos.iter_mut().filter(|s| of_image(s.0)) {
                bytes.skip(usize::try_from(into).map_err(|_| SIZE_OVERFLOW)?);
            }
            let groups = fetched.shared_groups.iter_mut();
            let members = groups.flat_map(|group| &mut group.members);
            for (_, _, offset, len) in members.filter(|member| of_image(member.1)) {
                *offset = offset.checked_add(into).ok_or(SIZE_OVERFLOW)?;
                *len = texels.len;
            }
        }
        Ok(())
    }

    /// Adds a buffer image to `acc` if a window holds all of it where a view can start.
    fn look_up_texels(
        &self,
        texels: &BufferTexels,
        lookup: &mut SsboLookup<'_>,
        bus: &mut dyn GpuMemoryBus,
        acc: &mut StageSsboAcc,
        written: &mut Vec<WrittenWindow>,
    ) -> Result<(), GpuExecError> {
        let into = self.bytes_before(texels);
        let start = texels.address.saturating_sub(into);
        let len = into.checked_add(texels.len).ok_or(SIZE_OVERFLOW)?;
        let probed = lookup.cache.get_or_probe_for_access(
            start,
            BindingReach::exactly(len),
            u64::from(self.align),
            texels.writable,
            Some(lookup.dirty_surfaces),
            Some(lookup.perf),
            bus,
        );
        // Whoever reads the image from guest memory reports what is wrong with it.
        let Ok((mut bytes, _)) = probed else {
            return Ok(());
        };
        let window_len = usize::try_from(len).map_err(|_| SIZE_OVERFLOW)?;
        let texels_len = usize::try_from(texels.len).map_err(|_| SIZE_OVERFLOW)?;
        let offset = bytes.offset as u64;
        let first_texel = offset.saturating_add(into);
        if bytes.content_id == 0
            || bytes.len() < window_len
            || !first_texel.is_multiple_of(self.texel_align.max(1))
        {
            return Ok(());
        }
        bytes.truncate(window_len);
        acc.probed_bytes = acc.probed_bytes.saturating_add(len);
        let range = GpuVAddrRange::new(GpuVAddr::new(start), ByteLen::new(len))
            .map_err(|_| SIZE_OVERFLOW)?;
        let end = texels.address.saturating_add(texels.len);
        acc.ranges.push((range, texels.writable));
        acc.min_ends.push(end);
        if texels.writable {
            acc.dirty_spans.push((texels.address, end));
            let base = start.saturating_sub(offset);
            written.push((texels.binding, base, bytes.content_id, 0, texels_len, true));
            acc.writebacks.push(SsboWritebackEntry {
                binding: texels.binding,
                guest_va: GpuVAddr::new(texels.address),
                sub_offset: 0,
                upload_logical: Vec::new(),
            });
        } else {
            acc.dirty_spans.push((0, 0));
        }
        acc.slices
            .push((ShaderStage::Compute, texels.binding, bytes));
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
pub(super) mod tests {
    use viberden_gpu_core::maxwell::GpuMemoryReader;
    use viberden_shader::ir::SsboWriteExtent;
    use viberden_types::{ContentEpoch, PageIndex};

    use super::*;
    use crate::maxwell_3d::ResidentSsboUpdate;

    pub(in crate::maxwell_3d_sink) const MIB: u64 = 1 << 20;
    pub(in crate::maxwell_3d_sink) const VA: u64 = 0x1_0000_0000;

    /// Memory mapped one to one up to `mapped`. The guest maps the rest right after a read.
    pub(in crate::maxwell_3d_sink) struct GrowingBus {
        pub(in crate::maxwell_3d_sink) mapped: u64,
        pub(in crate::maxwell_3d_sink) grows_to: Vec<u64>,
        pub(in crate::maxwell_3d_sink) generation: u64,
    }

    impl GpuMemoryReader for GrowingBus {
        fn read_gpu(&mut self, _gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            dst.fill(0);
            if let Some(mapped) = self.grows_to.pop() {
                self.mapped = mapped;
                self.generation += 1;
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for GrowingBus {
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
            Some(1)
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.generation)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            let start = gpu_va.get();
            if start < VA || start + len.get() > VA + self.mapped {
                return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
            }
            out.push((start, len.get()));
            Ok(())
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            let pages = gpu_va.get() >> 12..=(gpu_va.get() + len.get() - 1) >> 12;
            Ok(Some(
                pages
                    .map(|p| (PageIndex::new(p), ContentEpoch::new(1)))
                    .collect(),
            ))
        }
    }

    pub(in crate::maxwell_3d_sink) fn binding(index: u32, writable: bool) -> SsboBinding {
        SsboBinding {
            binding: index,
            cbuf_binding: 0,
            cbuf_byte_offset: index * 8,
            writable,
            min_byte_range: 4,
            write_extent: SsboWriteExtent::default(),
            array: None,
            size_follows: false,
        }
    }

    /// Resolves buffers at the given offsets and returns which content each binding ends up with.
    fn resolve(
        cache: &mut SsboContentCache,
        bus: &mut GrowingBus,
        buffers: &[(u64, bool)],
    ) -> Result<Vec<(u32, u64)>, GpuExecError> {
        resolve_with_texels(cache, bus, buffers, &[], 1)
    }

    fn resolve_with_texels(
        cache: &mut SsboContentCache,
        bus: &mut GrowingBus,
        buffers: &[(u64, bool)],
        texels: &[BufferTexels],
        texel_align: u64,
    ) -> Result<Vec<(u32, u64)>, GpuExecError> {
        let fetched = fetch_with_texels(cache, bus, buffers, texels, texel_align)?;
        let mut contents: Vec<_> = fetched
            .ssbos
            .iter()
            .map(|(binding, bytes, _)| (*binding, bytes.content_id))
            .collect();
        for group in &fetched.shared_groups {
            let content = group.resident.map_or(0, |window| window.content_id);
            contents.extend(group.members.iter().map(|m| (m.1, content)));
        }
        contents.sort_unstable();
        Ok(contents)
    }

    fn fetch_with_texels(
        cache: &mut SsboContentCache,
        bus: &mut GrowingBus,
        buffers: &[(u64, bool)],
        texels: &[BufferTexels],
        texel_align: u64,
    ) -> Result<FetchedComputeSsbos, GpuExecError> {
        let cbuf: Vec<u8> = buffers
            .iter()
            .flat_map(|(off, _)| (VA + off).to_le_bytes())
            .collect();
        let bindings: Vec<_> = (0..).zip(buffers).map(|(i, b)| binding(i, b.1)).collect();
        let dispatch = DispatchSsbos {
            bindings: &bindings,
            texels,
            texel_align,
            cbufs: &[(ShaderStage::Compute, 0, cbuf)],
            cta_thread_dim: [1; 3],
            cta_raster_dim: Some([1; 3]),
            align: 16,
        };
        let mut lookup = SsboLookup {
            cache,
            dirty_surfaces: &DirtySurfaceIndex::default(),
            perf: &Vk3dPerfAtomics::default(),
            last_err: &mut None,
        };
        let fetched = dispatch.resolve(&mut lookup, bus, StageSsboAcc::default(), &mut Vec::new());
        fetched.map(|(fetched, _)| fetched)
    }

    #[test]
    fn a_dispatch_names_no_buffer_that_was_replaced_while_it_was_prepared() {
        for writable in [false, true] {
            let mut cache = SsboContentCache::default();
            let mut bus = GrowingBus {
                mapped: 2 * MIB,
                grows_to: vec![3 * MIB],
                generation: 1,
            };
            let named = resolve(&mut cache, &mut bus, &[(0, writable), (MIB, false)]).unwrap();
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(
                named,
                [(0, cache.next_content_id), (1, cache.next_content_id)]
            );
            // The buffer it replaced lives until the next command, which cannot name it any more.
            let evicts = |updates: Vec<ResidentSsboUpdate>| {
                updates
                    .iter()
                    .filter(|u| matches!(u, ResidentSsboUpdate::Evict { .. }))
                    .count()
            };
            assert_eq!(evicts(cache.take_pending_updates()), 0);
            assert_eq!(evicts(cache.take_pending_updates()), 1);
        }
    }

    #[test]
    fn a_buffer_image_joins_the_buffers_only_where_a_view_can_start() {
        let mut cache = SsboContentCache::default();
        let mut bus = GrowingBus {
            mapped: MIB,
            grows_to: Vec::new(),
            generation: 1,
        };
        let image = BufferTexels {
            binding: 5,
            address: VA + 64,
            len: 64,
            writable: true,
        };
        let past_the_end = BufferTexels {
            address: VA + MIB - 32,
            ..image
        };
        let mut with = |texels, align| {
            resolve_with_texels(&mut cache, &mut bus, &[(0, false)], &[texels], align)
                .unwrap()
                .iter()
                .map(|named| named.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(with(image, 64), [0, 5]);
        assert_eq!(with(image, 128), [0]);
        assert_eq!(with(past_the_end, 1), [0]);
        let between = BufferTexels {
            address: VA + 72,
            ..image
        };
        assert_eq!(with(between, 8), [0, 5]);
        assert_eq!(with(between, 16), [0]);
    }

    #[test]
    fn a_buffer_image_starts_anywhere_in_the_window_of_the_buffers_around_it() {
        let image = |writable| BufferTexels {
            binding: 5,
            address: VA + 0x1004,
            len: 64,
            writable,
        };
        // Storage buffers of these tests start at multiples of 16.
        for (buffers, writable) in [
            (vec![], true),
            (vec![(0x1000, false)], false),
            (vec![(0x1000, true)], false),
            (vec![(0x1000, false), (0x1010, false)], true),
        ] {
            let mut cache = SsboContentCache::default();
            let mut bus = GrowingBus {
                mapped: MIB,
                grows_to: Vec::new(),
                generation: 1,
            };
            let texels = [image(writable)];
            let fetched = fetch_with_texels(&mut cache, &mut bus, &buffers, &texels, 4).unwrap();
            assert_eq!(cache.entries.len(), 1, "two buffers for the same memory");
            let (&base, _) = cache.entries.iter().next().unwrap();
            let alone = fetched.ssbos.iter().filter(|s| s.0 == 5);
            let alone = alone.map(|(_, bytes, _)| (bytes.offset as u64, bytes.len() as u64));
            let shared = fetched.shared_groups.iter().flat_map(|group| {
                let window = group.resident.unwrap().buf_offset;
                let of_image = group.members.iter().filter(|member| member.1 == 5);
                of_image.map(move |member| (window + member.2, member.3))
            });
            let places: Vec<_> = alone.chain(shared).collect();
            assert_eq!(places, [(VA + 0x1004 - base, 64)], "{buffers:?}");
            let aligned = |group: &crate::kepler_compute_sink::ComputeSharedSsboGroup| {
                let buffers = group.members.iter().filter(|member| member.1 != 5);
                buffers.clone().all(|member| member.2 % 16 == 0)
            };
            assert!(fetched.shared_groups.iter().all(aligned));
        }
    }

    #[test]
    fn a_dispatch_whose_memory_never_stops_changing_is_given_up() {
        let mut cache = SsboContentCache::default();
        let mut bus = GrowingBus {
            mapped: 2 * MIB,
            grows_to: (3..99).rev().map(|mib| mib * MIB).collect(),
            generation: 1,
        };
        let named = resolve(&mut cache, &mut bus, &[(0, false), (MIB, false)]);
        assert_eq!(
            named,
            Err(GpuExecError::InvalidSurface(
                "compute_ssbo_windows_unsettled"
            ))
        );
    }
}
