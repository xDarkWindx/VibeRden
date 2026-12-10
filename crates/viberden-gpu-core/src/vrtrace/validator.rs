//! Stateful `.vrtrace` v1 invariant validator shared by [`crate::vrtrace::VrTraceWriter`] and wire decoding.

use std::collections::{BTreeMap, BTreeSet};

use viberden_types::{
    AddressSpaceHandle, ByteLen, ChannelHandle, FrameId, GUEST_PAGE_MASK, GUEST_PAGE_SIZE,
    GpuVAddr, GuestPAddr, WorkSeq,
};

use super::types::{
    AddressSpaceKind::{self, Gmmu, Smmu},
    EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS, MIN_TRACE_ADDRESS_BITS, PresentLayer,
    SurfaceBacking, SurfaceMemoryLayout, SyncpointState, VrTraceError as E, VrTraceLimits,
    VrTraceRecord as R, Xxh3Hash128,
};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum TracePhase {
    #[default]
    Snapshot,
    Stream,
    Ended,
}

use TracePhase::{Ended, Snapshot, Stream};

fn ensure(ok: bool, err: E) -> Result<(), E> {
    ok.then_some(()).ok_or(err)
}

pub(super) fn limit_err(field: &'static str, actual: usize, limit: usize) -> E {
    E::LimitExceeded {
        field,
        actual: u64::try_from(actual).unwrap_or(u64::MAX),
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}

pub(super) fn check_cap(field: &'static str, actual: usize, limit: usize) -> Result<(), E> {
    ensure(actual <= limit, limit_err(field, actual, limit))
}

fn check_seq(kind: &'static str, actual: u64, previous: u64, strict: bool) -> Result<(), E> {
    let ok = if strict {
        actual > previous
    } else {
        actual >= previous
    };
    let err = E::NonMonotonicSequence {
        kind,
        actual,
        previous,
    };
    ensure(ok, err)
}

fn reject_dups<T: Ord>(iter: impl IntoIterator<Item = T>, kind: &'static str) -> Result<(), E> {
    let mut seen = BTreeSet::new();
    for item in iter {
        ensure(seen.insert(item), E::DuplicateItem(kind))?;
    }
    Ok(())
}

fn crop_fits(pos: u32, size: u32, bound: u32) -> bool {
    size > 0 && pos.checked_add(size).is_some_and(|end| end <= bound)
}

/// Enforces all `.vrtrace` v1 phase, handle, alignment, bounds, limit, and sequence invariants.
#[derive(Debug, Default, Clone)]
pub(crate) struct VrTraceValidator {
    limits: VrTraceLimits,
    phase: TracePhase,
    record_count: usize,
    spaces: BTreeMap<AddressSpaceHandle, (AddressSpaceKind, u64)>,
    channels: BTreeMap<ChannelHandle, u64>,
    engine_subchannels: BTreeSet<(ChannelHandle, u8)>,
    blobs: BTreeMap<Xxh3Hash128, (u64, bool)>,
    snapshot_ranges: BTreeMap<u64, u64>,
    syncpoints: BTreeSet<u32>,
    snapshot_semaphores: BTreeSet<(AddressSpaceHandle, GpuVAddr, ByteLen)>,
    last_work_seq: WorkSeq,
    last_submit_work_seq: WorkSeq,
    last_frame_id: FrameId,
}

impl VrTraceValidator {
    pub(crate) fn new(limits: VrTraceLimits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }

    pub(crate) fn validate_record(&mut self, record: &R) -> Result<(), E> {
        let next = self.record_count.saturating_add(1);
        check_cap("max_records", next, self.limits.max_records)?;
        match record {
            R::AddressSpaceCreate {
                space,
                kind,
                address_bits,
            } => self.check_space_create(*space, *kind, *address_bits),
            R::GmmuMap {
                space,
                gpu_va,
                paddr,
                len,
            } => self.check_map((*space, Gmmu), gpu_va.get(), *paddr, *len, "gmmu_map"),
            R::SmmuMap {
                space,
                device_va,
                paddr,
                len,
            } => self.check_map((*space, Smmu), device_va.get(), *paddr, *len, "smmu_map"),
            R::ChannelCreate {
                channel,
                address_space,
            } => {
                self.require_snapshot("ChannelCreate")?;
                let limit = self.space_limit(*address_space, Gmmu)?;
                ensure(
                    !self.channels.contains_key(channel),
                    E::DuplicateItem("channel"),
                )?;
                self.channels.insert(*channel, limit);
                Ok(())
            }
            R::EngineState(state) => self.check_engine(state),
            R::MemoryBlob { hash, data } => self.check_blob(*hash, data),
            R::MemoryRangeRef {
                paddr,
                len,
                blob_hash,
                blob_offset,
            } => self.check_range_ref(*paddr, *len, *blob_hash, *blob_offset),
            R::SyncpointSnapshot { syncpoints } => self.check_syncpoints(syncpoints),
            R::SnapshotEnd => {
                self.require_snapshot("SnapshotEnd")?;
                let orphans = self.blobs.values().filter(|&&(_, used)| !used).count();
                ensure(orphans == 0, E::OrphanMemoryBlob(orphans))?;
                self.phase = Stream;
                Ok(())
            }
            R::SemaphoreRegionChange {
                space,
                gpu_va,
                len,
                enabled,
            } => self.check_semaphore(*space, *gpu_va, *len, *enabled),
            R::CpuWrite {
                paddr,
                work_seq,
                bytes,
            } => self.check_cpu_write(*paddr, *work_seq, bytes),
            R::GpuSubmit {
                channel,
                work_seq,
                gpfifo_entries,
                inline_words,
            } => self.check_gpu_submit(*channel, *work_seq, gpfifo_entries, inline_words),
            R::GmmuUnmap { space, gpu_va, len } => {
                self.require_stream("GmmuUnmap")?;
                self.check_va((*space, Gmmu), gpu_va.get(), *len, true, "gmmu_unmap")
            }
            R::SmmuUnmap {
                space,
                device_va,
                len,
            } => {
                self.require_stream("SmmuUnmap")?;
                self.check_va((*space, Smmu), device_va.get(), *len, true, "smmu_unmap")
            }
            R::ChannelResume { channel, work_seq } => {
                self.require_stream("ChannelResume")?;
                let _ = self.channel_limit(*channel)?;
                check_seq("work_seq", work_seq.get(), self.last_work_seq.get(), false)?;
                self.last_work_seq = *work_seq;
                Ok(())
            }
            R::Present {
                frame_id,
                layers,
                fences,
            } => self.check_present(*frame_id, layers, fences.len()),
            R::End => {
                self.require_stream("End")?;
                self.phase = Ended;
                Ok(())
            }
        }?;
        self.record_count = next;
        Ok(())
    }

    pub(crate) fn finish(&self) -> Result<(), E> {
        ensure(self.phase == Ended, E::IncompleteTrace)
    }

    pub(super) fn check_snapshot_memory_range(&self, base: GuestPAddr, len: u64) -> Result<(), E> {
        self.require_snapshot("push_snapshot_memory")?;
        let end = base
            .get()
            .checked_add(len)
            .ok_or(E::AddressOutOfRange("push_snapshot_memory"))?;
        let no_ov = !self.has_snapshot_overlap(base.get(), end);
        ensure(no_ov, E::OverlappingSnapshotRange(base, ByteLen::new(len)))
    }

    pub(super) fn check_snapshot_memory_caps(
        &self,
        new_blobs: usize,
        extra_records: usize,
    ) -> Result<(), E> {
        let blobs = self.blobs.len().saturating_add(new_blobs);
        check_cap("max_memory_blobs", blobs, self.limits.max_memory_blobs)?;
        let recs = self.record_count.saturating_add(extra_records);
        check_cap("max_records", recs, self.limits.max_records)
    }

    pub(super) fn has_blob(&self, hash: Xxh3Hash128) -> bool {
        self.blobs.contains_key(&hash)
    }

    pub(super) const fn max_blob_bytes(&self) -> u32 {
        self.limits.max_blob_bytes
    }

    pub(super) fn reserve_zero_snapshot_range(&mut self, start: u64, end: u64) {
        self.snapshot_ranges.insert(start, end);
    }

    fn require_snapshot(&self, rec: &'static str) -> Result<(), E> {
        ensure(self.phase == Snapshot, E::InvalidPhase(rec, "Snapshot"))
    }

    fn require_stream(&self, rec: &'static str) -> Result<(), E> {
        ensure(self.phase == Stream, E::InvalidPhase(rec, "Stream"))
    }

    fn require_active(&self, rec: &'static str) -> Result<(), E> {
        let err = E::InvalidPhase(rec, "Snapshot or Stream");
        ensure(self.phase != Ended, err)
    }

    fn space_limit(&self, sp: AddressSpaceHandle, exp: AddressSpaceKind) -> Result<u64, E> {
        match self.spaces.get(&sp) {
            Some(&(kind, limit)) if kind == exp => Ok(limit),
            _ => Err(E::UnknownReference(match exp {
                Gmmu => "gmmu address_space",
                Smmu => "smmu address_space",
            })),
        }
    }

    fn channel_limit(&self, ch: ChannelHandle) -> Result<u64, E> {
        self.channels
            .get(&ch)
            .copied()
            .ok_or(E::UnknownReference("channel"))
    }

    fn check_va(
        &self,
        target: (AddressSpaceHandle, AddressSpaceKind),
        va: u64,
        len: ByteLen,
        aligned: bool,
        ctx: &'static str,
    ) -> Result<(), E> {
        let limit = self.space_limit(target.0, target.1)?;
        ensure(!len.is_zero(), E::EmptyRange(ctx))?;
        let mis = aligned && ((va & GUEST_PAGE_MASK) != 0 || (len.get() & GUEST_PAGE_MASK) != 0);
        ensure(!mis, E::Misaligned(ctx))?;
        let ok = va.checked_add(len.get()).is_some_and(|end| end <= limit);
        ensure(ok, E::AddressOutOfRange(ctx))
    }

    fn has_snapshot_overlap(&self, start: u64, end: u64) -> bool {
        let prev = self.snapshot_ranges.range(..=start).next_back();
        let next = self.snapshot_ranges.range(start..).next();
        prev.is_some_and(|(_, &pe)| pe > start) || next.is_some_and(|(&ns, _)| ns < end)
    }

    fn check_space_create(
        &mut self,
        sp: AddressSpaceHandle,
        k: AddressSpaceKind,
        b: u32,
    ) -> Result<(), E> {
        self.require_snapshot("AddressSpaceCreate")?;
        let ok_bits = (MIN_TRACE_ADDRESS_BITS..=MAX_TRACE_ADDRESS_BITS).contains(&b);
        ensure(ok_bits, E::InvalidAddressBits(b))?;
        let fresh = !self.spaces.contains_key(&sp);
        ensure(fresh, E::DuplicateItem("address_space"))?;
        self.spaces.insert(sp, (k, 1_u64.wrapping_shl(b)));
        Ok(())
    }

    fn check_map(
        &self,
        target: (AddressSpaceHandle, AddressSpaceKind),
        va: u64,
        paddr: GuestPAddr,
        len: ByteLen,
        ctx: &'static str,
    ) -> Result<(), E> {
        self.require_active(ctx)?;
        self.check_va(target, va, len, true, ctx)?;
        ensure(paddr.is_aligned(GUEST_PAGE_SIZE), E::Misaligned(ctx))?;
        ensure(paddr.checked_add(len).is_some(), E::AddressOutOfRange(ctx))
    }

    fn check_engine(&mut self, st: &EngineState) -> Result<(), E> {
        self.require_snapshot("EngineState")?;
        let limit = self.channel_limit(st.channel)?;
        let bad = E::InvalidEngineState;
        ensure(st.subchannel <= MAX_SUBCHANNEL, bad("subchannel > 7"))?;
        ensure(st.engine_class != 0, bad("engine_class == 0"))?;
        let key = (st.channel, st.subchannel);
        let fresh = !self.engine_subchannels.contains(&key);
        ensure(fresh, E::DuplicateItem("engine_subchannel"))?;
        let qmd_ok = st.qmd_addr.is_none_or(|va| va.get() < limit);
        ensure(qmd_ok, E::AddressOutOfRange("engine_state_qmd"))?;
        let l = &self.limits;
        check_cap("max_engine_regs", st.regs.len(), l.max_engine_regs)?;
        let (ram, pos) = (st.macro_ram.len(), st.macro_positions.len());
        check_cap("max_macro_ram_words", ram, l.max_macro_ram_words)?;
        check_cap("max_macro_positions", pos, l.max_macro_positions)?;
        reject_dups(st.regs.iter().map(|r| r.offset), "engine_reg_offset")?;
        let idx_iter = st.macro_positions.iter().map(|p| p.index);
        reject_dups(idx_iter, "macro_position_index")?;
        for mp in &st.macro_positions {
            let ok = usize::try_from(mp.start_word).is_ok_and(|w| w < ram);
            ensure(ok, bad("macro start_word out of range"))?;
        }
        self.engine_subchannels.insert(key);
        Ok(())
    }

    fn check_blob(&mut self, hash: Xxh3Hash128, data: &[u8]) -> Result<(), E> {
        self.require_snapshot("MemoryBlob")?;
        ensure(!data.is_empty(), E::EmptyRange("memory_blob"))?;
        let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
        let max = u64::from(self.limits.max_blob_bytes);
        let err = E::LimitExceeded {
            field: "max_blob_bytes",
            actual: len,
            limit: max,
        };
        ensure(len <= max, err)?;
        let next = self.blobs.len().saturating_add(1);
        check_cap("max_memory_blobs", next, self.limits.max_memory_blobs)?;
        let bad = E::InvalidMemoryBlob;
        ensure(data.iter().any(|&b| b != 0), bad("all-zero blob"))?;
        let fresh = !self.blobs.contains_key(&hash);
        ensure(fresh, E::DuplicateItem("memory_blob"))?;
        ensure(Xxh3Hash128::of(data) == hash, bad("xxh3-128 mismatch"))?;
        self.blobs.insert(hash, (len, false));
        Ok(())
    }

    fn check_range_ref(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        h: Xxh3Hash128,
        off: u32,
    ) -> Result<(), E> {
        self.require_snapshot("MemoryRangeRef")?;
        ensure(!len.is_zero(), E::EmptyRange("memory_range_ref"))?;
        let oob = E::AddressOutOfRange("memory_range_ref");
        let end = paddr.get().checked_add(len.get()).ok_or(oob)?;
        let &(blob_len, _) = self
            .blobs
            .get(&h)
            .ok_or(E::UnknownReference("memory_blob"))?;
        let slice_end = u64::from(off).checked_add(len.get());
        let fits = slice_end.is_some_and(|e| e <= blob_len);
        ensure(fits, E::AddressOutOfRange("memory_range_ref_blob"))?;
        let no_ov = !self.has_snapshot_overlap(paddr.get(), end);
        ensure(no_ov, E::OverlappingSnapshotRange(paddr, len))?;
        if let Some(entry) = self.blobs.get_mut(&h) {
            entry.1 = true;
        }
        self.snapshot_ranges.insert(paddr.get(), end);
        Ok(())
    }

    fn check_syncpoints(&mut self, sps: &[SyncpointState]) -> Result<(), E> {
        self.require_snapshot("SyncpointSnapshot")?;
        let total = self.syncpoints.len().saturating_add(sps.len());
        check_cap("max_syncpoints", total, self.limits.max_syncpoints)?;
        let mut batch = BTreeSet::new();
        for sp in sps {
            let fresh = !self.syncpoints.contains(&sp.id) && batch.insert(sp.id);
            ensure(fresh, E::DuplicateItem("syncpoint"))?;
        }
        self.syncpoints.extend(batch);
        Ok(())
    }

    fn check_semaphore(
        &mut self,
        sp: AddressSpaceHandle,
        va: GpuVAddr,
        len: ByteLen,
        en: bool,
    ) -> Result<(), E> {
        self.require_active("SemaphoreRegionChange")?;
        self.check_va((sp, Gmmu), va.get(), len, false, "semaphore_region")?;
        if self.phase == Snapshot {
            let err = E::InvalidPhase("SemaphoreRegionChange(disabled)", "Stream");
            ensure(en, err)?;
            let fresh = self.snapshot_semaphores.insert((sp, va, len));
            ensure(fresh, E::DuplicateItem("semaphore_region"))?;
        }
        Ok(())
    }

    fn check_cpu_write(&mut self, paddr: GuestPAddr, seq: WorkSeq, bytes: &[u8]) -> Result<(), E> {
        self.require_stream("CpuWrite")?;
        ensure(!bytes.is_empty(), E::EmptyRange("cpu_write"))?;
        let n = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let ok = paddr.get().checked_add(n).is_some();
        ensure(ok, E::AddressOutOfRange("cpu_write"))?;
        check_seq("work_seq", seq.get(), self.last_work_seq.get(), false)?;
        self.last_work_seq = seq;
        Ok(())
    }

    fn check_gpu_submit(
        &mut self,
        ch: ChannelHandle,
        seq: WorkSeq,
        gp: &[u64],
        inl: &[u32],
    ) -> Result<(), E> {
        self.require_stream("GpuSubmit")?;
        let _ = self.channel_limit(ch)?;
        let has_work = !gp.is_empty() || !inl.is_empty();
        ensure(has_work, E::EmptyRange("gpu_submit"))?;
        let l = &self.limits;
        check_cap("max_gpfifo_entries", gp.len(), l.max_gpfifo_entries)?;
        check_cap("max_inline_words", inl.len(), l.max_inline_words)?;
        check_seq("work_seq", seq.get(), self.last_work_seq.get(), false)?;
        let prev = self.last_submit_work_seq.get();
        check_seq("submit_work_seq", seq.get(), prev, true)?;
        self.last_work_seq = seq;
        self.last_submit_work_seq = seq;
        Ok(())
    }

    fn check_present(
        &mut self,
        fid: FrameId,
        layers: &[PresentLayer],
        fences: usize,
    ) -> Result<(), E> {
        self.require_stream("Present")?;
        check_seq("frame_id", fid.get(), self.last_frame_id.get(), true)?;
        let l = &self.limits;
        check_cap("max_present_layers", layers.len(), l.max_present_layers)?;
        check_cap("max_present_fences", fences, l.max_present_fences)?;
        for layer in layers {
            self.check_present_layer(layer)?;
        }
        self.last_frame_id = fid;
        Ok(())
    }

    fn check_present_layer(&self, layer: &PresentLayer) -> Result<(), E> {
        let bad = E::InvalidPresentLayer;
        let c = layer.crop;
        // `crop_fits` enforces `0 < crop <= layer`, which also guarantees `width > 0 && height > 0`.
        let crop_ok =
            crop_fits(c.x, c.width, layer.width) && crop_fits(c.y, c.height, layer.height);
        ensure(crop_ok, bad("layer or crop dimensions out of bounds"))?;
        let bpp = layer.format.bytes_per_pixel();
        let min_bytes = match layer.layout {
            SurfaceMemoryLayout::Linear { stride_bytes } => {
                let row = layer.width.checked_mul(bpp).ok_or(bad("stride overflow"))?;
                ensure(stride_bytes >= row, bad("stride too small"))?;
                u64::from(stride_bytes).saturating_mul(u64::from(layer.height))
            }
            SurfaceMemoryLayout::TegraBlockLinear {
                block_height_log2: h,
                block_depth_log2: d,
            } => {
                ensure(h <= 5 && d <= 4, bad("block-linear log2 out of range"))?;
                let px = u64::from(layer.width).saturating_mul(u64::from(layer.height));
                px.checked_mul(u64::from(bpp)).ok_or(bad("size overflow"))?
            }
        };
        match layer.backing {
            SurfaceBacking::GuestPhysical { paddr } => {
                let ok = paddr.get().checked_add(min_bytes).is_some();
                ensure(ok, E::AddressOutOfRange("present_layer_physical"))
            }
            SurfaceBacking::GpuVirtual {
                address_space,
                gpu_va,
            } => {
                let limit = self.space_limit(address_space, Gmmu)?;
                let end = gpu_va.get().checked_add(min_bytes);
                let ok = end.is_some_and(|e| e <= limit);
                ensure(ok, E::AddressOutOfRange("present_layer_gpu_va"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, DepKind, DepTicket, DeviceAddr, FrameId,
        GpuVAddr, GuestPAddr, Platform, TitleId, WorkSeq,
    };

    use super::super::{
        AddressSpaceKind, EngineState, MacroPosition, PixelFormat, PresentLayer, PresentTransform,
        RegWrite, SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState,
        VrTraceDocument, VrTraceError, VrTraceLimits, VrTraceMetadata, VrTraceRecord,
        VrTraceWriter, Xxh3Hash128,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_meta() -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch2,
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            trace_revision: 1,
            producer_build: String::from("0.1.0+15adf19"),
            memory_layout: String::from("12gb"),
            effective_policies: String::from("memory_layout=12gb,read_trap=exact"),
            surface_width: 1280,
            surface_height: 720,
        }
    }

    fn h_space(idx: u32) -> AddressSpaceHandle {
        AddressSpaceHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn h_chan(idx: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn base_writer(limits: VrTraceLimits) -> VrTraceWriter {
        let mut w = VrTraceWriter::new(sample_meta(), limits).unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(0),
            kind: AddressSpaceKind::Gmmu,
            address_bits: 13,
        })
        .unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(1),
            kind: AddressSpaceKind::Smmu,
            address_bits: 13,
        })
        .unwrap();
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: h_chan(0),
            address_space: h_space(0),
        })
        .unwrap();
        w
    }

    fn sample_layer(backing: SurfaceBacking, layout: SurfaceMemoryLayout) -> PresentLayer {
        PresentLayer {
            backing,
            layout,
            width: 16,
            height: 8,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 16,
                height: 8,
            },
            transform: PresentTransform::Identity,
        }
    }

    #[test]
    fn writer_validates_init_phases_max_records_and_document_partitions() {
        assert_send_sync::<VrTraceDocument>();
        assert_send_sync::<VrTraceWriter>();

        let bad_lim = VrTraceLimits {
            max_records: 0,
            ..VrTraceLimits::default()
        };
        assert_eq!(
            VrTraceWriter::new(sample_meta(), bad_lim).unwrap_err(),
            VrTraceError::ZeroLimit("max_records")
        );

        let mut bad_meta = sample_meta();
        bad_meta.trace_revision = 0;
        assert!(matches!(
            VrTraceWriter::new(bad_meta, VrTraceLimits::default()),
            Err(VrTraceError::InvalidMetadata("trace_revision", _))
        ));

        // Incomplete in Snapshot and Stream phases.
        let w_snap = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        assert_eq!(w_snap.finish(), Err(VrTraceError::IncompleteTrace));

        let mut w_stream = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        w_stream.end_snapshot().unwrap();
        assert_eq!(w_stream.finish(), Err(VrTraceError::IncompleteTrace));

        // Exact max_records == 2 allows SnapshotEnd + End, rejects 3rd record.
        let limits = VrTraceLimits {
            max_records: 2,
            ..VrTraceLimits::default()
        };
        let mut w = VrTraceWriter::new(sample_meta(), limits).unwrap();
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::End),
            Err(VrTraceError::LimitExceeded {
                field: "max_records",
                actual: 3,
                limit: 2,
            })
        );
        let doc = w.finish().unwrap();
        assert_eq!(doc.metadata(), &sample_meta());
        assert_eq!(doc.records().len(), 2);
        assert_eq!(doc.snapshot_records(), &[VrTraceRecord::SnapshotEnd]);
        assert_eq!(doc.stream_records(), &[VrTraceRecord::End]);

        // After End (with generous max_records), every record fails with InvalidPhase.
        let mut w_ended = base_writer(VrTraceLimits::default());
        w_ended.end_snapshot().unwrap();
        w_ended.push_record(VrTraceRecord::End).unwrap();
        assert!(matches!(
            w_ended.push_record(VrTraceRecord::End),
            Err(VrTraceError::InvalidPhase("End", "Stream"))
        ));
        assert!(matches!(
            w_ended.push_record(VrTraceRecord::GmmuMap {
                space: h_space(0),
                gpu_va: GpuVAddr::ZERO,
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x1000),
            }),
            Err(VrTraceError::InvalidPhase("gmmu_map", "Snapshot or Stream"))
        ));
        assert!(matches!(
            w_ended.push_record(VrTraceRecord::SemaphoreRegionChange {
                space: h_space(0),
                gpu_va: GpuVAddr::ZERO,
                len: ByteLen::new(4),
                enabled: false,
            }),
            Err(VrTraceError::InvalidPhase(
                "SemaphoreRegionChange",
                "Snapshot or Stream"
            ))
        ));
    }

    #[test]
    fn address_spaces_maps_unmaps_and_channels_enforce_bounds_and_alignment() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: h_space(0),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 12,
            }),
            Err(VrTraceError::InvalidAddressBits(12))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: h_space(0),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 49,
            }),
            Err(VrTraceError::InvalidAddressBits(49))
        );
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(0),
            kind: AddressSpaceKind::Gmmu,
            address_bits: 13,
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: h_space(0),
                kind: AddressSpaceKind::Smmu,
                address_bits: 40,
            }),
            Err(VrTraceError::DuplicateItem("address_space"))
        );
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(1),
            kind: AddressSpaceKind::Smmu,
            address_bits: 48,
        })
        .unwrap();

        // ChannelCreate rejects SMMU, unknown space, and duplicate channel.
        assert_eq!(
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: h_chan(0),
                address_space: h_space(1),
            }),
            Err(VrTraceError::UnknownReference("gmmu address_space"))
        );
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: h_chan(0),
            address_space: h_space(0),
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: h_chan(0),
                address_space: h_space(0),
            }),
            Err(VrTraceError::DuplicateItem("channel"))
        );
    }

    #[test]
    fn maps_and_unmaps_enforce_alignment_bounds_and_phases() {
        let mut w = base_writer(VrTraceLimits::default());
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(1),
            kind: AddressSpaceKind::Smmu,
            address_bits: 48,
        })
        .unwrap_err();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(2),
            kind: AddressSpaceKind::Smmu,
            address_bits: 48,
        })
        .unwrap();

        // GmmuMap / SmmuMap kind mismatch, empty, alignment, VA limit, and paddr overflow.
        assert_eq!(
            w.push_record(VrTraceRecord::SmmuMap {
                space: h_space(0),
                device_va: DeviceAddr::ZERO,
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x1000),
            }),
            Err(VrTraceError::UnknownReference("smmu address_space"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::GmmuMap {
                space: h_space(0),
                gpu_va: GpuVAddr::ZERO,
                paddr: GuestPAddr::ZERO,
                len: ByteLen::ZERO,
            }),
            Err(VrTraceError::EmptyRange("gmmu_map"))
        );
        for (va, paddr, len) in [
            (0x1004, 0x1000, 0x1000),
            (0x1000, 0x1000, 0x1004),
            (0x1000, 0x1004, 0x1000),
        ] {
            assert_eq!(
                w.push_record(VrTraceRecord::GmmuMap {
                    space: h_space(0),
                    gpu_va: GpuVAddr::new(va),
                    paddr: GuestPAddr::new(paddr),
                    len: ByteLen::new(len),
                }),
                Err(VrTraceError::Misaligned("gmmu_map"))
            );
        }
        // Exact 13-bit limit (8192) passes; +4096 fails; paddr overflow fails.
        w.push_record(VrTraceRecord::GmmuMap {
            space: h_space(0),
            gpu_va: GpuVAddr::new(0x1000),
            paddr: GuestPAddr::new(u64::MAX - 0x1FFF),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::GmmuMap {
                space: h_space(0),
                gpu_va: GpuVAddr::new(0x1000),
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x2000),
            }),
            Err(VrTraceError::AddressOutOfRange("gmmu_map"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::GmmuMap {
                space: h_space(0),
                gpu_va: GpuVAddr::ZERO,
                paddr: GuestPAddr::new(u64::MAX - 0xFFF),
                len: ByteLen::new(0x1000),
            }),
            Err(VrTraceError::AddressOutOfRange("gmmu_map"))
        );
        // 48-bit SMMU upper boundary succeeds.
        w.push_record(VrTraceRecord::SmmuMap {
            space: h_space(2),
            device_va: DeviceAddr::new((1_u64 << 48) - 0x1000),
            paddr: GuestPAddr::new(0x1000),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
    }

    #[test]
    fn unmaps_and_post_snapshot_creation_enforce_phase_and_kind() {
        let mut w = base_writer(VrTraceLimits::default());
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(2),
            kind: AddressSpaceKind::Smmu,
            address_bits: 48,
        })
        .unwrap();

        // Unmaps rejected in Snapshot, allowed in Stream; Snapshot-only records rejected in Stream.
        assert!(matches!(
            w.push_record(VrTraceRecord::GmmuUnmap {
                space: h_space(0),
                gpu_va: GpuVAddr::ZERO,
                len: ByteLen::new(0x1000),
            }),
            Err(VrTraceError::InvalidPhase("GmmuUnmap", "Stream"))
        ));
        w.end_snapshot().unwrap();
        assert!(matches!(
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: h_space(3),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            }),
            Err(VrTraceError::InvalidPhase("AddressSpaceCreate", "Snapshot"))
        ));
        assert!(matches!(
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: h_chan(1),
                address_space: h_space(0),
            }),
            Err(VrTraceError::InvalidPhase("ChannelCreate", "Snapshot"))
        ));
        w.push_record(VrTraceRecord::GmmuUnmap {
            space: h_space(0),
            gpu_va: GpuVAddr::new(0x1000),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
        w.push_record(VrTraceRecord::SmmuUnmap {
            space: h_space(2),
            device_va: DeviceAddr::new((1_u64 << 48) - 0x1000),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::SmmuUnmap {
                space: h_space(0),
                device_va: DeviceAddr::ZERO,
                len: ByteLen::new(0x1000),
            }),
            Err(VrTraceError::UnknownReference("smmu address_space"))
        );
    }

    #[test]
    fn engine_state_validates_bounds_limits_duplicates_and_atomicity() {
        let limits = VrTraceLimits {
            max_engine_regs: 2,
            max_macro_ram_words: 2,
            max_macro_positions: 2,
            ..VrTraceLimits::default()
        };
        let mut w = base_writer(limits);
        let mk = |sub: u8| EngineState {
            channel: h_chan(0),
            subchannel: sub,
            engine_class: 0xB197,
            qmd_addr: Some(GpuVAddr::new(8191)),
            regs: vec![
                RegWrite {
                    offset: 1,
                    value: 10,
                },
                RegWrite {
                    offset: 2,
                    value: 20,
                },
            ],
            macro_ram: vec![0xAA, 0xBB],
            macro_positions: vec![
                MacroPosition {
                    index: 0,
                    start_word: 0,
                },
                MacroPosition {
                    index: 1,
                    start_word: 1,
                },
            ],
        };

        // Unknown channel, subchannel > 7, engine_class == 0, QMD == limit.
        let mut bad = mk(0);
        bad.channel = h_chan(9);
        assert_eq!(
            w.push_record(VrTraceRecord::EngineState(Box::new(bad))),
            Err(VrTraceError::UnknownReference("channel"))
        );
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(mk(8)))),
            Err(VrTraceError::InvalidEngineState(_))
        ));
        let mut zero_cls = mk(0);
        zero_cls.engine_class = 0;
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(zero_cls))),
            Err(VrTraceError::InvalidEngineState(_))
        ));
        let mut bad_qmd = mk(0);
        bad_qmd.qmd_addr = Some(GpuVAddr::new(8192));
        assert_eq!(
            w.push_record(VrTraceRecord::EngineState(Box::new(bad_qmd))),
            Err(VrTraceError::AddressOutOfRange("engine_state_qmd"))
        );
    }

    fn sample_engine(sub: u8) -> EngineState {
        EngineState {
            channel: h_chan(0),
            subchannel: sub,
            engine_class: 0xB197,
            qmd_addr: Some(GpuVAddr::new(8191)),
            regs: vec![
                RegWrite {
                    offset: 1,
                    value: 10,
                },
                RegWrite {
                    offset: 2,
                    value: 20,
                },
            ],
            macro_ram: vec![0xAA, 0xBB],
            macro_positions: vec![
                MacroPosition {
                    index: 0,
                    start_word: 0,
                },
                MacroPosition {
                    index: 1,
                    start_word: 1,
                },
            ],
        }
    }

    #[test]
    fn engine_state_validates_caps_duplicates_and_atomicity() {
        let limits = VrTraceLimits {
            max_engine_regs: 2,
            max_macro_ram_words: 2,
            max_macro_positions: 2,
            ..VrTraceLimits::default()
        };
        let mut w = base_writer(limits);
        let mk = sample_engine;

        // Caps and duplicate reg/macro checks + out-of-range start_word (including empty RAM).
        let mut too_many_regs = mk(0);
        too_many_regs.regs.push(RegWrite {
            offset: 3,
            value: 30,
        });
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(too_many_regs))),
            Err(VrTraceError::LimitExceeded {
                field: "max_engine_regs",
                ..
            })
        ));
        let mut too_much_ram = mk(0);
        too_much_ram.macro_ram.push(0xCC);
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(too_much_ram))),
            Err(VrTraceError::LimitExceeded {
                field: "max_macro_ram_words",
                ..
            })
        ));
        let mut too_many_pos = mk(0);
        too_many_pos.macro_positions.push(MacroPosition {
            index: 2,
            start_word: 0,
        });
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(too_many_pos))),
            Err(VrTraceError::LimitExceeded {
                field: "max_macro_positions",
                ..
            })
        ));
        let mut dup_reg = mk(0);
        dup_reg.regs[1].offset = 1;
        assert_eq!(
            w.push_record(VrTraceRecord::EngineState(Box::new(dup_reg))),
            Err(VrTraceError::DuplicateItem("engine_reg_offset"))
        );
        let mut dup_pos = mk(0);
        dup_pos.macro_positions[1].index = 0;
        assert_eq!(
            w.push_record(VrTraceRecord::EngineState(Box::new(dup_pos))),
            Err(VrTraceError::DuplicateItem("macro_position_index"))
        );
        let mut bad_word = mk(7);
        bad_word.macro_positions[1].start_word = 2;
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(bad_word))),
            Err(VrTraceError::InvalidEngineState(_))
        ));
        let mut empty_ram = mk(7);
        empty_ram.macro_ram.clear();
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(empty_ram))),
            Err(VrTraceError::InvalidEngineState(_))
        ));

        // Atomicity: prior failures on subchannel 7 did not reserve it; subchannel 7 succeeds now.
        w.push_record(VrTraceRecord::EngineState(Box::new(mk(7))))
            .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::EngineState(Box::new(mk(7)))),
            Err(VrTraceError::DuplicateItem("engine_subchannel"))
        );
        let mut no_qmd = mk(6);
        no_qmd.qmd_addr = None;
        no_qmd.macro_ram.clear();
        no_qmd.macro_positions.clear();
        w.push_record(VrTraceRecord::EngineState(Box::new(no_qmd)))
            .unwrap();

        w.end_snapshot().unwrap();
        assert!(matches!(
            w.push_record(VrTraceRecord::EngineState(Box::new(mk(5)))),
            Err(VrTraceError::InvalidPhase("EngineState", "Snapshot"))
        ));
    }

    #[test]
    fn memory_blobs_range_refs_overlaps_and_orphan_guard_enforced() {
        let limits = VrTraceLimits {
            max_blob_bytes: 8,
            max_memory_blobs: 2,
            ..VrTraceLimits::default()
        };
        let mut w = VrTraceWriter::new(sample_meta(), limits).unwrap();
        let d1 = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let h1 = Xxh3Hash128::of(&d1);
        let d2 = vec![9, 10, 11, 12];
        let h2 = Xxh3Hash128::of(&d2);

        // Blob errors: empty, >max_blob_bytes, all-zero, hash mismatch, duplicate, >max_memory_blobs.
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryBlob {
                hash: Xxh3Hash128::of(&[]),
                data: Vec::new(),
            }),
            Err(VrTraceError::EmptyRange("memory_blob"))
        );
        let too_big = vec![1_u8; 9];
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryBlob {
                hash: Xxh3Hash128::of(&too_big),
                data: too_big,
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_blob_bytes",
                actual: 9,
                limit: 8,
            })
        );
        let zeros = vec![0_u8; 4];
        assert!(matches!(
            w.push_record(VrTraceRecord::MemoryBlob {
                hash: Xxh3Hash128::of(&zeros),
                data: zeros,
            }),
            Err(VrTraceError::InvalidMemoryBlob(_))
        ));
        assert!(matches!(
            w.push_record(VrTraceRecord::MemoryBlob {
                hash: h2,
                data: d1.clone(),
            }),
            Err(VrTraceError::InvalidMemoryBlob(_))
        ));

        w.push_record(VrTraceRecord::MemoryBlob {
            hash: h1,
            data: d1.clone(),
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryBlob { hash: h1, data: d1 }),
            Err(VrTraceError::DuplicateItem("memory_blob"))
        );
        w.push_record(VrTraceRecord::MemoryBlob { hash: h2, data: d2 })
            .unwrap();
        let d3 = vec![0xFF];
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryBlob {
                hash: Xxh3Hash128::of(&d3),
                data: d3,
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_memory_blobs",
                actual: 3,
                limit: 2,
            })
        );

        // SnapshotEnd rejects 2 orphan blobs without changing phase.
        assert_eq!(w.end_snapshot(), Err(VrTraceError::OrphanMemoryBlob(2)));
    }

    #[test]
    fn memory_range_refs_enforce_slices_overlaps_and_orphan_clearing() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        let d1 = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let h1 = Xxh3Hash128::of(&d1);
        let d2 = vec![9, 10, 11, 12];
        let h2 = Xxh3Hash128::of(&d2);
        w.push_record(VrTraceRecord::MemoryBlob { hash: h1, data: d1 })
            .unwrap();
        w.push_record(VrTraceRecord::MemoryBlob { hash: h2, data: d2 })
            .unwrap();

        // RangeRef validation: empty, paddr overflow, unknown blob, slice out of bounds.
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1000),
                len: ByteLen::ZERO,
                blob_hash: h1,
                blob_offset: 0,
            }),
            Err(VrTraceError::EmptyRange("memory_range_ref"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(u64::MAX - 2),
                len: ByteLen::new(4),
                blob_hash: h1,
                blob_offset: 0,
            }),
            Err(VrTraceError::AddressOutOfRange("memory_range_ref"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1000),
                len: ByteLen::new(4),
                blob_hash: Xxh3Hash128::of(b"missing"),
                blob_offset: 0,
            }),
            Err(VrTraceError::UnknownReference("memory_blob"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1000),
                len: ByteLen::new(5),
                blob_hash: h1,
                blob_offset: 4,
            }),
            Err(VrTraceError::AddressOutOfRange("memory_range_ref_blob"))
        );

        // Place [0x1000, 0x1004) and [0x1008, 0x100C); test prev-overlap, next-overlap, and exact adjacent fit.
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x1000),
            len: ByteLen::new(4),
            blob_hash: h1,
            blob_offset: 4,
        })
        .unwrap();
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x1008),
            len: ByteLen::new(4),
            blob_hash: h2,
            blob_offset: 0,
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1003),
                len: ByteLen::new(2),
                blob_hash: h1,
                blob_offset: 0,
            }),
            Err(VrTraceError::OverlappingSnapshotRange(
                GuestPAddr::new(0x1003),
                ByteLen::new(2),
            ))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1006),
                len: ByteLen::new(3),
                blob_hash: h1,
                blob_offset: 0,
            }),
            Err(VrTraceError::OverlappingSnapshotRange(
                GuestPAddr::new(0x1006),
                ByteLen::new(3),
            ))
        );
        // Exact gap [0x1004, 0x1008) adjacent on both sides passes!
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x1004),
            len: ByteLen::new(4),
            blob_hash: h1,
            blob_offset: 0,
        })
        .unwrap();
        w.end_snapshot().unwrap();
        assert!(matches!(
            w.end_snapshot(),
            Err(VrTraceError::InvalidPhase("SnapshotEnd", "Snapshot"))
        ));
    }

    #[test]
    fn syncpoints_and_semaphore_regions_enforce_snapshot_and_stream_rules() {
        let limits = VrTraceLimits {
            max_syncpoints: 3,
            ..VrTraceLimits::default()
        };
        // SyncpointSnapshot works without any address space or channel (session-level).
        let mut w = VrTraceWriter::new(sample_meta(), limits).unwrap();
        w.push_record(VrTraceRecord::SyncpointSnapshot {
            syncpoints: Vec::new(),
        })
        .unwrap();
        // Intra-batch duplicate is atomic (does not commit id=1).
        assert_eq!(
            w.push_record(VrTraceRecord::SyncpointSnapshot {
                syncpoints: vec![
                    SyncpointState { id: 1, value: 10 },
                    SyncpointState { id: 1, value: 20 },
                ],
            }),
            Err(VrTraceError::DuplicateItem("syncpoint"))
        );
        w.push_record(VrTraceRecord::SyncpointSnapshot {
            syncpoints: vec![
                SyncpointState { id: 1, value: 10 },
                SyncpointState { id: 2, value: 20 },
            ],
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::SyncpointSnapshot {
                syncpoints: vec![SyncpointState { id: 2, value: 30 }],
            }),
            Err(VrTraceError::DuplicateItem("syncpoint"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::SyncpointSnapshot {
                syncpoints: vec![
                    SyncpointState { id: 3, value: 30 },
                    SyncpointState { id: 4, value: 40 },
                ],
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_syncpoints",
                actual: 4,
                limit: 3,
            })
        );
        w.push_record(VrTraceRecord::SyncpointSnapshot {
            syncpoints: vec![SyncpointState { id: 3, value: 30 }],
        })
        .unwrap();

        // Semaphore regions: unaligned allowed, GMMU only, Snapshot requires enabled & unique.
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(0),
            kind: AddressSpaceKind::Gmmu,
            address_bits: 13,
        })
        .unwrap();
        assert!(matches!(
            w.push_record(VrTraceRecord::SemaphoreRegionChange {
                space: h_space(0),
                gpu_va: GpuVAddr::new(0x1004),
                len: ByteLen::new(4),
                enabled: false,
            }),
            Err(VrTraceError::InvalidPhase(
                "SemaphoreRegionChange(disabled)",
                "Stream"
            ))
        ));
        w.push_record(VrTraceRecord::SemaphoreRegionChange {
            space: h_space(0),
            gpu_va: GpuVAddr::new(8188),
            len: ByteLen::new(4),
            enabled: true,
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::SemaphoreRegionChange {
                space: h_space(0),
                gpu_va: GpuVAddr::new(8188),
                len: ByteLen::new(4),
                enabled: true,
            }),
            Err(VrTraceError::DuplicateItem("semaphore_region"))
        );

        w.end_snapshot().unwrap();
        assert!(matches!(
            w.push_record(VrTraceRecord::SyncpointSnapshot {
                syncpoints: Vec::new(),
            }),
            Err(VrTraceError::InvalidPhase("SyncpointSnapshot", "Snapshot"))
        ));
        // Stream allows disabling and repeating identical semaphore regions.
        for enabled in [false, true, false] {
            w.push_record(VrTraceRecord::SemaphoreRegionChange {
                space: h_space(0),
                gpu_va: GpuVAddr::new(8188),
                len: ByteLen::new(4),
                enabled,
            })
            .unwrap();
        }
    }

    #[test]
    fn stream_work_seq_rules_enforced_across_writes_submits_and_resumes() {
        let limits = VrTraceLimits {
            max_gpfifo_entries: 2,
            max_inline_words: 2,
            ..VrTraceLimits::default()
        };
        let mut w = base_writer(limits);
        assert!(matches!(
            w.push_record(VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::ZERO,
                work_seq: WorkSeq::ZERO,
                bytes: vec![1],
            }),
            Err(VrTraceError::InvalidPhase("CpuWrite", "Stream"))
        ));
        w.end_snapshot().unwrap();

        // CpuWrite errors: empty, overflow.
        assert_eq!(
            w.push_record(VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::ZERO,
                work_seq: WorkSeq::ZERO,
                bytes: Vec::new(),
            }),
            Err(VrTraceError::EmptyRange("cpu_write"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::new(u64::MAX),
                work_seq: WorkSeq::ZERO,
                bytes: vec![1],
            }),
            Err(VrTraceError::AddressOutOfRange("cpu_write"))
        );

        // Multiple CpuWrites at WorkSeq::ZERO and WorkSeq(5) allowed before GpuSubmit(5).
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x100),
            work_seq: WorkSeq::ZERO,
            bytes: vec![1],
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(0),
                work_seq: WorkSeq::ZERO,
                gpfifo_entries: vec![1],
                inline_words: Vec::new(),
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "submit_work_seq",
                actual: 0,
                previous: 0,
            })
        );
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x100),
            work_seq: WorkSeq::new(5),
            bytes: vec![2],
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::new(0x100),
                work_seq: WorkSeq::new(4),
                bytes: vec![3],
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "work_seq",
                actual: 4,
                previous: 5,
            })
        );
    }

    #[test]
    fn gpu_submits_enforce_caps_and_strict_work_seq() {
        let mut w = base_writer(VrTraceLimits {
            max_gpfifo_entries: 2,
            max_inline_words: 2,
            ..VrTraceLimits::default()
        });
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x100),
            work_seq: WorkSeq::new(5),
            bytes: vec![2],
        })
        .unwrap();

        // GpuSubmit validation: unknown channel, empty work, caps, exact equal work_seq after CpuWrite.
        assert_eq!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(9),
                work_seq: WorkSeq::new(5),
                gpfifo_entries: vec![1],
                inline_words: Vec::new(),
            }),
            Err(VrTraceError::UnknownReference("channel"))
        );
        assert_eq!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(0),
                work_seq: WorkSeq::new(5),
                gpfifo_entries: Vec::new(),
                inline_words: Vec::new(),
            }),
            Err(VrTraceError::EmptyRange("gpu_submit"))
        );
        assert!(matches!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(0),
                work_seq: WorkSeq::new(5),
                gpfifo_entries: vec![1, 2, 3],
                inline_words: Vec::new(),
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_gpfifo_entries",
                ..
            })
        ));
        assert!(matches!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(0),
                work_seq: WorkSeq::new(5),
                gpfifo_entries: Vec::new(),
                inline_words: vec![1, 2, 3],
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_inline_words",
                ..
            })
        ));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: h_chan(0),
            work_seq: WorkSeq::new(5),
            gpfifo_entries: vec![1, 2],
            inline_words: Vec::new(),
        })
        .unwrap();
        // Repeating submit at WorkSeq(5) fails; advancing to 6 via inline-only succeeds.
        assert_eq!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(0),
                work_seq: WorkSeq::new(5),
                gpfifo_entries: Vec::new(),
                inline_words: vec![9],
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "submit_work_seq",
                actual: 5,
                previous: 5,
            })
        );
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x100),
            work_seq: WorkSeq::new(7),
            bytes: vec![4],
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: h_chan(0),
                work_seq: WorkSeq::new(6),
                gpfifo_entries: Vec::new(),
                inline_words: vec![9],
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "work_seq",
                actual: 6,
                previous: 7,
            })
        );
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: h_chan(0),
            work_seq: WorkSeq::new(7),
            gpfifo_entries: Vec::new(),
            inline_words: vec![9, 10],
        })
        .unwrap();
    }

    #[test]
    fn channel_resume_validates_channel_and_advances_work_seq() {
        let mut w = base_writer(VrTraceLimits::default());
        w.end_snapshot().unwrap();
        // ChannelResume checks channel existence and updates last_work_seq.
        assert_eq!(
            w.push_record(VrTraceRecord::ChannelResume {
                channel: h_chan(9),
                work_seq: WorkSeq::new(7),
            }),
            Err(VrTraceError::UnknownReference("channel"))
        );
        w.push_record(VrTraceRecord::ChannelResume {
            channel: h_chan(0),
            work_seq: WorkSeq::new(8),
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::ChannelResume {
                channel: h_chan(0),
                work_seq: WorkSeq::new(7),
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "work_seq",
                actual: 7,
                previous: 8,
            })
        );
    }

    #[test]
    fn present_and_layer_validation_enforces_frame_ids_layouts_crops_and_backings() {
        let limits = VrTraceLimits {
            max_present_layers: 1,
            max_present_fences: 1,
            ..VrTraceLimits::default()
        };
        let mut w = base_writer(limits);
        w.end_snapshot().unwrap();

        // FrameId == 0 rejected; empty layers & fences allowed.
        assert_eq!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::ZERO,
                layers: Vec::new(),
                fences: Vec::new(),
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "frame_id",
                actual: 0,
                previous: 0,
            })
        );
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: Vec::new(),
            fences: Vec::new(),
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: Vec::new(),
                fences: Vec::new(),
            }),
            Err(VrTraceError::NonMonotonicSequence {
                kind: "frame_id",
                actual: 1,
                previous: 1,
            })
        );

        let good_lin = sample_layer(
            SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::new(u64::MAX - 512),
            },
            SurfaceMemoryLayout::Linear { stride_bytes: 64 },
        );
        let fence = DepTicket {
            kind: DepKind::Syncpoint,
            id: 0,
            value: 1,
        };
        assert!(matches!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(2),
                layers: vec![good_lin, good_lin],
                fences: Vec::new(),
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_present_layers",
                ..
            })
        ));
        assert!(matches!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(2),
                layers: Vec::new(),
                fences: vec![fence, fence],
            }),
            Err(VrTraceError::LimitExceeded {
                field: "max_present_fences",
                ..
            })
        ));
    }

    #[test]
    fn present_layer_validation_enforces_dims_crops_layouts_and_backings() {
        let mut w = base_writer(VrTraceLimits::default());
        w.end_snapshot().unwrap();
        let good_lin = sample_layer(
            SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::new(u64::MAX - 512),
            },
            SurfaceMemoryLayout::Linear { stride_bytes: 64 },
        );

        // Invalid layer cases do not advance last_frame_id.
        let mut bad_layers = Vec::new();
        let mut zero_w = good_lin;
        zero_w.width = 0;
        bad_layers.push(zero_w);
        let mut zero_h = good_lin;
        zero_h.height = 0;
        bad_layers.push(zero_h);
        for bad_crop in [
            SurfaceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 8,
            },
            SurfaceRect {
                x: 0,
                y: 0,
                width: 16,
                height: 0,
            },
            SurfaceRect {
                x: 1,
                y: 0,
                width: 16,
                height: 8,
            },
            SurfaceRect {
                x: 0,
                y: 1,
                width: 16,
                height: 8,
            },
            SurfaceRect {
                x: u32::MAX,
                y: 0,
                width: 1,
                height: 8,
            },
            SurfaceRect {
                x: 0,
                y: u32::MAX,
                width: 16,
                height: 1,
            },
        ] {
            let mut l = good_lin;
            l.crop = bad_crop;
            bad_layers.push(l);
        }
        let mut small_stride = good_lin;
        small_stride.layout = SurfaceMemoryLayout::Linear { stride_bytes: 63 };
        bad_layers.push(small_stride);
        let mut stride_ov = good_lin;
        stride_ov.width = u32::MAX;
        bad_layers.push(stride_ov);
        for (h, d) in [(6, 0), (5, 5)] {
            let mut bl = good_lin;
            bl.layout = SurfaceMemoryLayout::TegraBlockLinear {
                block_height_log2: h,
                block_depth_log2: d,
            };
            bad_layers.push(bl);
        }
        let mut bl_ov = sample_layer(
            SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::ZERO,
            },
            SurfaceMemoryLayout::TegraBlockLinear {
                block_height_log2: 5,
                block_depth_log2: 4,
            },
        );
        bl_ov.width = u32::MAX;
        bl_ov.height = u32::MAX;
        bl_ov.format = PixelFormat::Rgba16Float;
        bad_layers.push(bl_ov);

        for layer in bad_layers {
            assert!(matches!(
                w.push_record(VrTraceRecord::Present {
                    frame_id: FrameId::new(2),
                    layers: vec![layer],
                    fences: Vec::new(),
                }),
                Err(VrTraceError::InvalidPresentLayer(_))
            ));
        }
    }

    #[test]
    fn present_layer_backings_and_document_end_enforced() {
        let mut w = base_writer(VrTraceLimits::default());
        w.end_snapshot().unwrap();
        let good_lin = sample_layer(
            SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::new(u64::MAX - 512),
            },
            SurfaceMemoryLayout::Linear { stride_bytes: 64 },
        );
        let fence = DepTicket {
            kind: DepKind::Syncpoint,
            id: 0,
            value: 1,
        };

        // Physical and GPU-virtual backing bounds + SMMU rejection.
        let mut phys_ov = good_lin;
        phys_ov.backing = SurfaceBacking::GuestPhysical {
            paddr: GuestPAddr::new(u64::MAX - 511),
        };
        assert_eq!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(2),
                layers: vec![phys_ov],
                fences: Vec::new(),
            }),
            Err(VrTraceError::AddressOutOfRange("present_layer_physical"))
        );
        let mut gpu_smmu = good_lin;
        gpu_smmu.backing = SurfaceBacking::GpuVirtual {
            address_space: h_space(1),
            gpu_va: GpuVAddr::ZERO,
        };
        assert_eq!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(2),
                layers: vec![gpu_smmu],
                fences: Vec::new(),
            }),
            Err(VrTraceError::UnknownReference("gmmu address_space"))
        );
        let mut gpu_oob = good_lin;
        gpu_oob.backing = SurfaceBacking::GpuVirtual {
            address_space: h_space(0),
            gpu_va: GpuVAddr::new(8192 - 511),
        };
        assert_eq!(
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(2),
                layers: vec![gpu_oob],
                fences: Vec::new(),
            }),
            Err(VrTraceError::AddressOutOfRange("present_layer_gpu_va"))
        );

        // Exact valid Linear (physical at u64::MAX - 512) and BlockLinear (GPU VA at limit - 512) pass.
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(2),
            layers: vec![good_lin],
            fences: vec![fence],
        })
        .unwrap();
        let good_bl = sample_layer(
            SurfaceBacking::GpuVirtual {
                address_space: h_space(0),
                gpu_va: GpuVAddr::new(8192 - 512),
            },
            SurfaceMemoryLayout::TegraBlockLinear {
                block_height_log2: 5,
                block_depth_log2: 4,
            },
        );
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(3),
            layers: vec![good_bl],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let doc = w.finish().unwrap();
        assert_eq!(
            doc.snapshot_records().last(),
            Some(&VrTraceRecord::SnapshotEnd)
        );
        assert_eq!(doc.stream_records().last(), Some(&VrTraceRecord::End));
    }
}
