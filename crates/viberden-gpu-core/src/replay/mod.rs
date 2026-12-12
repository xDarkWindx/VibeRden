//! Pure `.vrtrace` v1 replay (`Front -> Back`) and `--record-from K` re-recording (Layer 1).
//!
//! Translates trace handles to local session handles, enforces bounded [`GuestSparseRam`] and
//! segmented `AddressSpace::translate_span` validation, maintains the Vulkan VUID ordering
//! invariant (`Create*`/`UploadBuffer` strictly outside `BeginRenderPass..EndRenderPass`), and
//! fails closed on unsupported Phase 0 records or present layers.

mod ram;
mod record_from;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;

use viberden_memory_model::{DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MappingEpochClock};
use viberden_policy::PresentFilterMode;
use viberden_types::{
    AddressSpaceDomain, AddressSpaceHandle, BufferDomain, BufferHandle, ByteLen, ChannelDomain,
    ChannelHandle, DepTicket, FrameId, GpuVAddr, GuestPAddr, Handle, ImageDomain, ImageHandle,
    PipelineDomain, SlotMap, WorkSeq,
};

pub use ram::ReplayLimits;
pub use record_from::RecordFromConfig;

use crate::pipeline::{
    AttachmentUse, BufferUsage, GpuOp, GpuOpKind, GpuVAddrRange, PassEndCounters, PassTracker,
    PipelineError as E, PipelineKind, PresentPacket, QUAD_VERTEX_STRIDE_BYTES, RenderPacket as P,
    TemporalUpscaleInputs,
};
use crate::synthetic::{BoundTarget, FrontDecoder};
use crate::vrtrace::{
    AddressSpaceKind, EngineState, PixelFormat, PresentLayer, PresentTransform, SurfaceBacking,
    SurfaceMemoryLayout, VrTraceDocument, VrTraceRecord, Xxh3Hash128,
};
use ram::{
    GuestSparseRam, MaterializationBudget, backing_has_internal_overlap, backings_overlap,
    backings_overlap_counted, resolve_mapped_backing, to_u64,
};
use record_from::TraceRecorder;

const UNKNOWN_SPACE: E = E::ResourceError("unknown address_space");
const UNKNOWN_CHANNEL: E = E::ResourceError("unknown channel");

fn packet_extra_bytes(pkt: &P) -> u64 {
    match pkt {
        P::UploadBuffer { data, .. } => to_u64(data.len()),
        P::TemporalUpscale(_) => to_u64(size_of::<TemporalUpscaleInputs>()),
        P::Present(_) => to_u64(size_of::<PresentPacket>()),
        P::CreateBuffer { .. }
        | P::CreateImage { .. }
        | P::CreatePipeline { .. }
        | P::BeginRenderPass { .. }
        | P::DrawQuad { .. }
        | P::EndRenderPass => 0,
    }
}

fn count_stream_presents(doc: &VrTraceDocument) -> u64 {
    to_u64(
        doc.stream_records()
            .iter()
            .filter(|rec| matches!(rec, VrTraceRecord::Present { .. }))
            .count(),
    )
}

/// Diagnostic counters for vertex-buffer vs GPU-image physical alias scans.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VbAliasScanStats {
    /// Number of vertex-buffer alias checks executed.
    pub checks: u64,
    /// Total cached images examined across all checks.
    pub images_scanned: u64,
    /// Total physical segment pairs compared across all checks.
    pub segments_compared: u64,
}

/// Ordered [`crate::pipeline::RenderPacket`] batch produced for a single presented frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayFramePackets {
    pub frame_id: FrameId,
    pub packets: Vec<P>,
}

/// Result of replaying a `.vrtrace` document through [`TraceReplaySession`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayOutcome {
    pub frames: Vec<ReplayFramePackets>,
    pub pass_counters: PassEndCounters,
    pub vb_alias_scan_stats: VbAliasScanStats,
    pub materialized_packets: u64,
    pub materialized_bytes: u64,
    pub recorded_trace: Option<VrTraceDocument>,
    #[cfg(test)]
    pub(crate) image_backings: BTreeMap<ImageHandle, Vec<(GuestPAddr, ByteLen)>>,
}

fn new_slot_map<D, T>(max_slots: u32) -> Result<SlotMap<D, T>, E> {
    SlotMap::with_max_slots(max_slots).ok_or(E::ResourceError("zero slot map limit"))
}

const fn cap_err(field: &'static str, limit: u32) -> E {
    let lim = limit as u64;
    E::ReplayLimitExceeded(field, lim.saturating_add(1), lim)
}

const fn color_att(image: ImageHandle) -> AttachmentUse {
    AttachmentUse::whole_color(image)
}

#[derive(Debug)]
struct HandleCache<D, K: Clone + Ord> {
    slots: SlotMap<D, K>,
    by_key: BTreeMap<K, Handle<D>>,
    field: &'static str,
    limit: u32,
}

impl<D, K: Clone + Ord> HandleCache<D, K> {
    fn new(limit: u32, field: &'static str) -> Result<Self, E> {
        Ok(Self {
            slots: new_slot_map(limit)?,
            by_key: BTreeMap::new(),
            field,
            limit,
        })
    }

    fn get_or_insert(&mut self, key: K) -> Result<(Handle<D>, bool), E> {
        if let Some(&h) = self.by_key.get(&key) {
            return Ok((h, false));
        }
        let h = self
            .slots
            .insert(key.clone())
            .map_err(|_| cap_err(self.field, self.limit))?;
        self.by_key.insert(key, h);
        Ok((h, true))
    }
}

fn validate_present_layer(
    layers: &[PresentLayer],
) -> Result<(&PresentLayer, AddressSpaceHandle, GpuVAddr), E> {
    use E::UnsupportedPresentLayer as Bad;
    let [layer] = layers else {
        return Err(Bad("expected 1 present layer"));
    };
    let SurfaceBacking::GpuVirtual {
        address_space,
        gpu_va,
    } = layer.backing
    else {
        return Err(Bad("non-GpuVirtual backing"));
    };
    let SurfaceMemoryLayout::Linear { stride_bytes } = layer.layout else {
        return Err(Bad("non-Linear layout"));
    };
    if stride_bytes != layer.width.saturating_mul(4) {
        return Err(Bad("non-tight linear stride"));
    }
    if layer.format != PixelFormat::Rgba8Unorm {
        return Err(Bad("unsupported pixel format"));
    }
    if layer.transform != PresentTransform::Identity {
        return Err(Bad("unsupported transform"));
    }
    Ok((layer, address_space, gpu_va))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ImageBackingKey {
    segments: Vec<(GuestPAddr, ByteLen)>,
    width: u32,
    height: u32,
}

type BufferKey = (AddressSpaceHandle, GpuVAddr, u64);

#[derive(Debug)]
struct ChannelState {
    local_space: AddressSpaceHandle,
    decoder: FrontDecoder,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveUploadProof {
    segments: Vec<(GuestPAddr, ByteLen)>,
    packet_index: usize,
}

impl ActiveUploadProof {
    fn matches_metadata(
        &self,
        buffer: BufferHandle,
        offset_bytes: u64,
        segments: &[(GuestPAddr, ByteLen)],
        frame_packets: &[P],
        byte_len: u64,
    ) -> bool {
        if self.segments.as_slice() != segments {
            return false;
        }
        matches!(
            frame_packets.get(self.packet_index),
            Some(P::UploadBuffer {
                buffer: pkt_buf,
                offset_bytes: pkt_off,
                data,
            }) if *pkt_buf == buffer && *pkt_off == offset_bytes && to_u64(data.len()) == byte_len
        )
    }

    fn matches(
        &self,
        buffer: BufferHandle,
        offset_bytes: u64,
        segments: &[(GuestPAddr, ByteLen)],
        frame_packets: &[P],
        vb_data: &[u8],
    ) -> bool {
        if self.segments.as_slice() != segments {
            return false;
        }
        matches!(
            frame_packets.get(self.packet_index),
            Some(P::UploadBuffer {
                buffer: pkt_buf,
                offset_bytes: pkt_off,
                data,
            }) if *pkt_buf == buffer && *pkt_off == offset_bytes && data.as_ref() == vb_data
        )
    }
}

#[derive(Debug, Default)]
struct ReplayState {
    space_map: BTreeMap<AddressSpaceHandle, AddressSpaceHandle>,
    space_order: Vec<AddressSpaceHandle>,
    channel_map: BTreeMap<ChannelHandle, ChannelHandle>,
    channel_order: Vec<ChannelHandle>,
    pass_tracker: PassTracker,
    last_presented_frame: FrameId,
    pending_clear: Option<(ImageHandle, BoundTarget, [f32; 4])>,
    initialized_images: BTreeSet<ImageHandle>,
    cpu_dirty_images: BTreeSet<ImageHandle>,
    pre_cut_images: BTreeSet<ImageHandle>,
    recorder_active: bool,
    open_pass_target: Option<ImageHandle>,
    active_upload: Option<ActiveUploadProof>,
    vb_alias_scan_stats: VbAliasScanStats,
    frame_packets: Vec<P>,
    completed_frames: Vec<ReplayFramePackets>,
    syncpoints: BTreeMap<u32, u64>,
}

/// Pure Layer 1 `.vrtrace` v1 replay session (`Front -> Back` packet emission).
#[derive(Debug)]
pub struct TraceReplaySession {
    limits: ReplayLimits,
    budget: MaterializationBudget,
    present_filter: PresentFilterMode,
    clock: MappingEpochClock,
    ram: GuestSparseRam,
    spaces: SlotMap<AddressSpaceDomain, Option<GmmuAddressSpace>>,
    channels: SlotMap<ChannelDomain, ChannelState>,
    images: HandleCache<ImageDomain, ImageBackingKey>,
    buffers: HandleCache<BufferDomain, BufferKey>,
    pipelines: HandleCache<PipelineDomain, u8>,
    st: ReplayState,
}

impl TraceReplaySession {
    /// Creates a clean [`TraceReplaySession`] after validating `limits`.
    pub fn new(limits: ReplayLimits) -> Result<Self, E> {
        limits.validate()?;
        Ok(Self {
            limits,
            budget: MaterializationBudget::new(
                limits.max_total_packets,
                limits.max_total_materialized_bytes,
            ),
            present_filter: PresentFilterMode::default(),
            clock: MappingEpochClock::new(),
            ram: GuestSparseRam::new(limits.max_guest_ram_bytes),
            spaces: new_slot_map(limits.max_address_spaces)?,
            channels: new_slot_map(limits.max_channels)?,
            images: HandleCache::new(limits.max_images, "max_images")?,
            buffers: HandleCache::new(limits.max_buffers, "max_buffers")?,
            pipelines: HandleCache::new(limits.max_pipelines, "max_pipelines")?,
            st: ReplayState::default(),
        })
    }

    /// Configures the effective [`PresentFilterMode`] carried by emitted [`PresentPacket`] values.
    #[must_use]
    pub const fn with_present_filter(mut self, filter: PresentFilterMode) -> Self {
        self.present_filter = filter;
        self
    }

    /// Returns the effective [`PresentFilterMode`] configured on this session.
    #[must_use]
    pub const fn present_filter(&self) -> PresentFilterMode {
        self.present_filter
    }

    /// Returns the validated [`ReplayLimits`] configured on this session.
    #[must_use]
    pub const fn limits(&self) -> ReplayLimits {
        self.limits
    }

    /// Replays a validated [`VrTraceDocument`] through `Front -> Back` and returns per-frame
    /// [`crate::pipeline::RenderPacket`] sequences and [`PassEndCounters`].
    pub fn replay_document(self, doc: &VrTraceDocument) -> Result<ReplayOutcome, E> {
        self.replay_document_prefix(doc, None)
    }

    /// Replays at most the first `max_frames` presented frames of a validated [`VrTraceDocument`].
    ///
    /// Rejects `max_frames` greater than the document's valid presented frame count before
    /// materializing packets, and stops immediately after the `N`-th `Present` (`C9`/`P4`).
    pub fn replay_document_prefix(
        self,
        doc: &VrTraceDocument,
        max_frames: Option<NonZeroU64>,
    ) -> Result<ReplayOutcome, E> {
        self.run(doc, None, max_frames)
    }

    /// Replays a validated [`VrTraceDocument`] while recording a fresh self-contained trace
    /// starting at ordinal frame `record_from.from_frame` (1-based).
    pub fn replay_document_from(
        self,
        doc: &VrTraceDocument,
        cfg: &RecordFromConfig,
    ) -> Result<ReplayOutcome, E> {
        self.run(doc, Some(cfg), None)
    }

    fn replayed_frames(&self) -> u64 {
        u64::try_from(self.st.completed_frames.len()).unwrap_or(u64::MAX)
    }

    fn current_frame_ordinal(&self) -> u64 {
        self.replayed_frames().saturating_add(1)
    }

    fn run(
        mut self,
        doc: &VrTraceDocument,
        record_from: Option<&RecordFromConfig>,
        max_frames: Option<NonZeroU64>,
    ) -> Result<ReplayOutcome, E> {
        if let Some(limit) = max_frames {
            let total_presents = count_stream_presents(doc);
            if limit.get() > total_presents {
                return Err(E::FrameLimitExceedsTrace(limit.get(), total_presents));
            }
        }
        let mut blobs: BTreeMap<Xxh3Hash128, &[u8]> = BTreeMap::new();
        for rec in doc.snapshot_records() {
            self.apply_record(rec, &mut blobs)?;
        }
        let mut recorder: Option<TraceRecorder> = None;
        for rec in doc.stream_records() {
            if matches!(rec, VrTraceRecord::End) {
                break;
            }
            let record_frame_ordinal = self.current_frame_ordinal();
            if let Some(cfg) = record_from
                && recorder.is_none()
                && self.replayed_frames() == cfg.from_frame.get().saturating_sub(1)
            {
                recorder = Some(TraceRecorder::open(
                    doc.metadata(),
                    cfg,
                    &mut self,
                    record_frame_ordinal,
                )?);
                self.st.pre_cut_images = self.st.initialized_images.clone();
                self.st.recorder_active = true;
            }
            self.apply_record(rec, &mut blobs)?;
            if let Some(active) = recorder.as_mut() {
                active.forward_record(rec, &mut self, record_frame_ordinal)?;
            }
            if let Some(limit) = max_frames
                && self.replayed_frames() >= limit.get()
            {
                break;
            }
        }
        let recorded_trace = if let Some(cfg) = record_from {
            let replayed = self.replayed_frames();
            if cfg.from_frame.get() > replayed {
                return Err(E::RecordFromOutOfRange(cfg.from_frame.get(), replayed));
            }
            let active = recorder.ok_or(E::ResourceError("missing active trace recorder"))?;
            Some(active.finish(&mut self.budget, replayed)?)
        } else {
            None
        };
        #[cfg(test)]
        let image_backings = self
            .images
            .by_key
            .into_iter()
            .map(|(key, handle)| (handle, key.segments))
            .collect();
        Ok(ReplayOutcome {
            frames: self.st.completed_frames,
            pass_counters: self.st.pass_tracker.counters(),
            vb_alias_scan_stats: self.st.vb_alias_scan_stats,
            materialized_packets: self.budget.total_packets(),
            materialized_bytes: self.budget.total_bytes(),
            recorded_trace,
            #[cfg(test)]
            image_backings,
        })
    }

    fn gmmu(&self, h: AddressSpaceHandle) -> Result<&GmmuAddressSpace, E> {
        self.spaces
            .get(h)
            .ok()
            .and_then(Option::as_ref)
            .ok_or(UNKNOWN_SPACE)
    }

    fn gmmu_mut(&mut self, h: AddressSpaceHandle) -> Result<&mut GmmuAddressSpace, E> {
        self.spaces
            .get_mut(h)
            .ok()
            .and_then(Option::as_mut)
            .ok_or(UNKNOWN_SPACE)
    }

    fn local_space(&self, h: AddressSpaceHandle) -> Result<AddressSpaceHandle, E> {
        self.st.space_map.get(&h).copied().ok_or(UNKNOWN_SPACE)
    }

    fn local_channel(&self, h: ChannelHandle) -> Result<ChannelHandle, E> {
        self.st.channel_map.get(&h).copied().ok_or(UNKNOWN_CHANNEL)
    }

    fn push_packet(&mut self, pkt: P) -> Result<usize, E> {
        let next = self.st.frame_packets.len().saturating_add(1);
        if next > self.limits.max_packets_per_frame {
            self.st.active_upload = None;
            let act = u64::try_from(next).unwrap_or(u64::MAX);
            let lim = u64::try_from(self.limits.max_packets_per_frame).unwrap_or(u64::MAX);
            return Err(E::ReplayLimitExceeded("max_packets_per_frame", act, lim));
        }
        let frame_ord = self.current_frame_ordinal();
        if let Err(err) = self
            .budget
            .charge_packet(packet_extra_bytes(&pkt), frame_ord)
        {
            self.st.active_upload = None;
            return Err(err);
        }
        let idx = self.st.frame_packets.len();
        self.st.frame_packets.push(pkt);
        Ok(idx)
    }

    fn lookup_image_handle(&self, key: &ImageBackingKey) -> Result<Option<ImageHandle>, E> {
        // Every entry in `self.images.by_key` passed internal/external overlap validation on insert,
        // so exact cache hits avoid allocating and sorting backing intervals.
        if let Some(&h) = self.images.by_key.get(key) {
            return Ok(Some(h));
        }
        if backing_has_internal_overlap(&key.segments) {
            return Err(E::ResourceError("self-overlapping physical image backing"));
        }
        if self
            .images
            .by_key
            .keys()
            .any(|existing| backings_overlap(&existing.segments, &key.segments))
        {
            return Err(E::ResourceError("overlapping physical image backing"));
        }
        Ok(None)
    }

    fn resolve_image_handle(&mut self, key: ImageBackingKey) -> Result<(ImageHandle, bool), E> {
        if let Some(h) = self.lookup_image_handle(&key)? {
            return Ok((h, false));
        }
        self.images.get_or_insert(key)
    }

    fn backing_intersects_gpu_image(&mut self, segs: &[(GuestPAddr, ByteLen)]) -> bool {
        self.st.vb_alias_scan_stats.checks = self.st.vb_alias_scan_stats.checks.saturating_add(1);
        for key in self.images.by_key.keys() {
            self.st.vb_alias_scan_stats.images_scanned =
                self.st.vb_alias_scan_stats.images_scanned.saturating_add(1);
            let mut compared = 0_u64;
            let hit = backings_overlap_counted(&key.segments, segs, &mut compared);
            self.st.vb_alias_scan_stats.segments_compared = self
                .st
                .vb_alias_scan_stats
                .segments_compared
                .saturating_add(compared);
            if hit {
                return true;
            }
        }
        false
    }

    fn mark_cpu_dirty_images(&mut self, paddr: GuestPAddr, len: usize) {
        let byte_len = u64::try_from(len).unwrap_or(u64::MAX);
        let write_seg = [(paddr, ByteLen::new(byte_len))];
        for (key, &img) in &self.images.by_key {
            if backings_overlap(&key.segments, &write_seg) {
                self.st.cpu_dirty_images.insert(img);
            }
        }
    }

    fn maybe_create_image(
        &mut self,
        handle: ImageHandle,
        is_new: bool,
        t: BoundTarget,
    ) -> Result<(), E> {
        if is_new {
            let (width, height, format) = (t.width, t.height, PixelFormat::Rgba8Unorm);
            let _ = self.push_packet(P::CreateImage {
                handle,
                width,
                height,
                format,
            })?;
        }
        Ok(())
    }

    fn close_open_pass_packets(&mut self) -> Result<(), E> {
        if self.st.open_pass_target.take().is_some() {
            let _ = self.push_packet(P::EndRenderPass)?;
        }
        Ok(())
    }

    fn flush_pending_clear_packets(&mut self) -> Result<(), E> {
        if let Some((target, t, color)) = self.st.pending_clear.take() {
            let (width, height, clear_color) = (t.width, t.height, Some(color));
            let _ = self.push_packet(P::BeginRenderPass {
                target,
                width,
                height,
                clear_color,
            })?;
            let _ = self.push_packet(P::EndRenderPass)?;
        }
        Ok(())
    }

    fn flush_if_other_target(&mut self, img: ImageHandle) -> Result<(), E> {
        if matches!(self.st.pending_clear, Some((prev, ..)) if prev != img) {
            self.flush_pending_clear_packets()?;
        }
        Ok(())
    }

    fn apply_record<'a>(
        &mut self,
        rec: &'a VrTraceRecord,
        blobs: &mut BTreeMap<Xxh3Hash128, &'a [u8]>,
    ) -> Result<(), E> {
        use VrTraceRecord as R;
        match rec {
            R::AddressSpaceCreate {
                space,
                kind,
                address_bits,
            } => {
                self.handle_space_create(*space, *kind, *address_bits)?;
            }
            R::GmmuMap {
                space,
                gpu_va,
                paddr,
                len,
            } => {
                let local = self.local_space(*space)?;
                self.gmmu_mut(local)?
                    .map(*gpu_va, *paddr, *len)
                    .map_err(|_| E::ResourceError("gmmu map failed"))?;
            }
            R::GmmuUnmap { space, gpu_va, len } => {
                let local = self.local_space(*space)?;
                self.gmmu_mut(local)?
                    .unmap(*gpu_va, *len)
                    .map_err(|_| E::ResourceError("gmmu unmap failed"))?;
            }
            R::ChannelCreate {
                channel,
                address_space,
            } => {
                let local_space = self.local_space(*address_space)?;
                let state = ChannelState {
                    local_space,
                    decoder: FrontDecoder::default(),
                };
                let local_ch = self
                    .channels
                    .insert(state)
                    .map_err(|_| cap_err("max_channels", self.limits.max_channels))?;
                self.st.channel_map.insert(*channel, local_ch);
                self.st.channel_order.push(local_ch);
            }
            R::EngineState(state) => self.handle_engine_state(state)?,
            R::MemoryBlob { hash, data } => {
                blobs.insert(*hash, data.as_slice());
            }
            R::MemoryRangeRef {
                paddr,
                len,
                blob_hash,
                blob_offset,
            } => {
                self.apply_range_ref(*paddr, *len, *blob_hash, *blob_offset, blobs)?;
            }
            R::SnapshotEnd => blobs.clear(),
            R::SyncpointSnapshot { syncpoints } => {
                for sp in syncpoints {
                    self.st.syncpoints.insert(sp.id, sp.value);
                }
            }
            R::CpuWrite { paddr, bytes, .. } => {
                self.ram.write(*paddr, bytes)?;
                self.mark_cpu_dirty_images(*paddr, bytes.len());
            }
            R::GpuSubmit {
                channel,
                work_seq,
                gpfifo_entries,
                inline_words,
            } => {
                self.handle_gpu_submit(*channel, *work_seq, gpfifo_entries, inline_words)?;
            }
            R::Present {
                frame_id,
                layers,
                fences,
            } => self.handle_present(*frame_id, layers, fences)?,
            R::SmmuMap { .. } => return Err(E::UnsupportedRecord("SmmuMap")),
            R::SmmuUnmap { .. } => return Err(E::UnsupportedRecord("SmmuUnmap")),
            R::SemaphoreRegionChange { .. } => {
                return Err(E::UnsupportedRecord("SemaphoreRegionChange"));
            }
            R::ChannelResume { .. } => return Err(E::UnsupportedRecord("ChannelResume")),
            R::End => {}
        }
        Ok(())
    }

    fn handle_space_create(
        &mut self,
        trace_sp: AddressSpaceHandle,
        kind: AddressSpaceKind,
        bits: u32,
    ) -> Result<(), E> {
        if kind != AddressSpaceKind::Gmmu {
            return Err(E::UnsupportedRecord("AddressSpaceCreate(Smmu)"));
        }
        let local = self
            .spaces
            .insert(None)
            .map_err(|_| cap_err("max_address_spaces", self.limits.max_address_spaces))?;
        let gmmu =
            GmmuAddressSpace::with_config(local, self.clock.clone(), bits, DEFAULT_MAX_MAPPINGS)
                .map_err(|_| E::ResourceError("invalid GMMU address_bits"))?;
        if let Ok(slot) = self.spaces.get_mut(local) {
            *slot = Some(gmmu);
        }
        self.st.space_map.insert(trace_sp, local);
        self.st.space_order.push(local);
        Ok(())
    }

    fn apply_range_ref(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        hash: Xxh3Hash128,
        offset: u32,
        blobs: &BTreeMap<Xxh3Hash128, &[u8]>,
    ) -> Result<(), E> {
        use E::ResourceError as Res;
        let blob = blobs.get(&hash).ok_or(Res("unknown memory blob"))?;
        let off = usize::try_from(offset).map_err(|_| Res("blob offset"))?;
        let n = usize::try_from(len.get()).map_err(|_| Res("blob len"))?;
        let end = off.checked_add(n).ok_or(Res("blob slice overflow"))?;
        self.ram.write(
            paddr,
            blob.get(off..end).ok_or(Res("blob slice out of bounds"))?,
        )
    }

    fn handle_engine_state(&mut self, state: &EngineState) -> Result<(), E> {
        if state.subchannel != 0 {
            return Err(E::UnsupportedRecord("EngineState subchannel != 0"));
        }
        let local_ch = self.local_channel(state.channel)?;
        let decoder = FrontDecoder::from_engine_state(state)?;
        self.channels
            .get_mut(local_ch)
            .map_err(|_| UNKNOWN_CHANNEL)?
            .decoder = decoder;
        Ok(())
    }

    fn handle_gpu_submit(
        &mut self,
        ch: ChannelHandle,
        ws: WorkSeq,
        gpfifo: &[u64],
        words: &[u32],
    ) -> Result<(), E> {
        if !gpfifo.is_empty() {
            return Err(E::UnsupportedRecord("GpuSubmit(gpfifo_entries)"));
        }
        let local_ch = self.local_channel(ch)?;
        let (sp, ops) = {
            let st = self
                .channels
                .get_mut(local_ch)
                .map_err(|_| UNKNOWN_CHANNEL)?;
            let ops = st.decoder.push_words(local_ch, ws, words)?;
            st.decoder.finish_submit()?;
            (st.local_space, ops)
        };
        for op in &ops {
            if let Err(err) = self.consume_gpu_op(sp, op) {
                self.st.active_upload = None;
                return Err(err);
            }
        }
        Ok(())
    }

    pub(crate) fn consume_gpu_op(&mut self, sp: AddressSpaceHandle, op: &GpuOp) -> Result<(), E> {
        match op.kind {
            GpuOpKind::ClearColor {
                target,
                width,
                height,
                color_rgba,
            } => {
                let t = BoundTarget {
                    gpu_va: target,
                    width,
                    height,
                };
                self.handle_clear(sp, op, t, color_rgba)
            }
            GpuOpKind::DrawQuad {
                target,
                width,
                height,
                vertex_gpu_va,
                vertex_count,
            } => {
                let t = BoundTarget {
                    gpu_va: target,
                    width,
                    height,
                };
                self.handle_draw(sp, op, t, vertex_gpu_va, vertex_count)
            }
        }
    }

    fn resolve_attachment_range(
        &self,
        sp: AddressSpaceHandle,
        range: GpuVAddrRange,
        primary: (GpuVAddrRange, ImageHandle),
    ) -> Result<Option<AttachmentUse>, E> {
        if range == primary.0 {
            return Ok(Some(color_att(primary.1)));
        }
        let segs =
            resolve_mapped_backing(self.gmmu(sp)?, "op_attachment", range.gpu_va(), range.len())?;
        Ok(self
            .images
            .by_key
            .iter()
            .find(|(k, _)| k.segments == segs)
            .map(|(_, &img)| color_att(img)))
    }

    fn resolve_required_attachments(
        &self,
        sp: AddressSpaceHandle,
        ranges: &[GpuVAddrRange],
        primary: (GpuVAddrRange, ImageHandle),
    ) -> Result<Vec<AttachmentUse>, E> {
        let mut out = Vec::with_capacity(ranges.len());
        for &range in ranges {
            let att = self
                .resolve_attachment_range(sp, range, primary)?
                .ok_or(E::ResourceError("unknown attachment target in GpuOp"))?;
            out.push(att);
        }
        Ok(out)
    }

    fn resolve_sampled_attachments(
        &self,
        sp: AddressSpaceHandle,
        reads: &[GpuVAddrRange],
        vb_range: GpuVAddrRange,
        primary: (GpuVAddrRange, ImageHandle),
    ) -> Result<Vec<AttachmentUse>, E> {
        let mut out = Vec::new();
        for &range in reads {
            if range == vb_range {
                continue;
            }
            if let Some(att) = self.resolve_attachment_range(sp, range, primary)? {
                out.push(att);
            }
        }
        Ok(out)
    }

    fn handle_clear(
        &mut self,
        sp: AddressSpaceHandle,
        op: &GpuOp,
        t: BoundTarget,
        color: [f32; 4],
    ) -> Result<(), E> {
        let segments =
            resolve_mapped_backing(self.gmmu(sp)?, "clear_target", t.gpu_va, t.byte_len()?)?;
        let (img, is_new) = self.resolve_image_handle(ImageBackingKey {
            segments,
            width: t.width,
            height: t.height,
        })?;
        let primary = (t.vaddr_range()?, img);
        let cleared =
            self.resolve_required_attachments(sp, &op.actually_written_attachments, primary)?;
        let decision = self.st.pass_tracker.evaluate_clear(&cleared);
        if decision.end_pass {
            self.flush_if_other_target(img)?;
            self.close_open_pass_packets()?;
        }
        self.maybe_create_image(img, is_new, t)?;
        self.st.pending_clear = Some((img, t, color));
        self.st.initialized_images.insert(img);
        self.st.cpu_dirty_images.remove(&img);
        if self.st.recorder_active {
            self.st.pre_cut_images.remove(&img);
        }
        Ok(())
    }

    fn check_draw_target_ready(&self, img: ImageHandle) -> Result<(), E> {
        if self.st.cpu_dirty_images.contains(&img) {
            return Err(E::UnsupportedRecord(
                "cpu write to cached image backing without upload support",
            ));
        }
        let has_pending_clear = self
            .st
            .pending_clear
            .as_ref()
            .is_some_and(|(h, _, _)| *h == img);
        if !has_pending_clear {
            if !self.st.initialized_images.contains(&img) {
                return Err(E::ResourceError("draw on uninitialized target image"));
            }
            if self.st.pre_cut_images.contains(&img) {
                return Err(E::UnsupportedRecord(
                    "record-from depends on pre-cut rendered image",
                ));
            }
        }
        Ok(())
    }

    fn read_draw_vb_budgeted(
        &self,
        sp: AddressSpaceHandle,
        vb_va: GpuVAddr,
        cap: u64,
        vb_segments: &[(GuestPAddr, ByteLen)],
        vb_len: ByteLen,
    ) -> Result<Vec<u8>, E> {
        let can_reuse_meta = self
            .buffers
            .by_key
            .get(&(sp, vb_va, cap))
            .is_some_and(|&b| {
                self.st.active_upload.as_ref().is_some_and(|proof| {
                    proof.matches_metadata(b, 0, vb_segments, &self.st.frame_packets, vb_len.get())
                })
            });
        if !can_reuse_meta {
            let need = to_u64(size_of::<P>()).saturating_add(vb_len.get());
            let _ = self
                .budget
                .check_additional_bytes(need, self.current_frame_ordinal())?;
        }
        self.ram.read_backing_segments(vb_segments, vb_len)
    }

    fn handle_draw(
        &mut self,
        sp: AddressSpaceHandle,
        op: &GpuOp,
        t: BoundTarget,
        vb_va: GpuVAddr,
        count: u32,
    ) -> Result<(), E> {
        let vb_bytes = u64::from(count).saturating_mul(u64::from(QUAD_VERTEX_STRIDE_BYTES));
        let vb_len = ByteLen::new(vb_bytes);
        let vb_range = GpuVAddrRange::new(vb_va, vb_len)?;
        let (segments, vb_segments) = {
            let space = self.gmmu(sp)?;
            let segments = resolve_mapped_backing(space, "draw_target", t.gpu_va, t.byte_len()?)?;
            let vb_segments = resolve_mapped_backing(space, "vertex_buffer", vb_va, vb_len)?;
            (segments, vb_segments)
        };
        if self.backing_intersects_gpu_image(&vb_segments) {
            return Err(E::UnsupportedRecord(
                "vertex buffer aliases gpu-produced image backing without readback support",
            ));
        }
        let key = ImageBackingKey {
            segments,
            width: t.width,
            height: t.height,
        };
        let Some(img) = self.lookup_image_handle(&key)? else {
            return Err(E::ResourceError("draw on uninitialized target image"));
        };
        self.check_draw_target_ready(img)?;
        let primary = (t.vaddr_range()?, img);
        let bound = self.resolve_required_attachments(sp, &op.bound_attachments, primary)?;
        let written =
            self.resolve_required_attachments(sp, &op.actually_written_attachments, primary)?;
        let sampled = self.resolve_sampled_attachments(sp, &op.reads, vb_range, primary)?;
        self.st
            .pass_tracker
            .validate_draw_bindings(&bound, &written)?;

        let cap = vb_bytes.saturating_add(255) & !255;
        let vb_data = self.read_draw_vb_budgeted(sp, vb_va, cap, &vb_segments, vb_len)?;
        let (buf, buf_new) = self.buffers.get_or_insert((sp, vb_va, cap))?;
        let (pipe, pipe_new) = self.pipelines.get_or_insert(0)?;
        let reuse_upload = self.st.active_upload.as_ref().is_some_and(|proof| {
            proof.matches(buf, 0, &vb_segments, &self.st.frame_packets, &vb_data)
        });
        if !reuse_upload
            && self.st.open_pass_target.is_some()
            && self
                .st
                .pass_tracker
                .peek_draw_hazard(&bound, &sampled, &written)
                .is_none()
        {
            let _ = self.st.pass_tracker.end_pass_for_transfer();
            self.close_open_pass_packets()?;
        }
        let decision = self
            .st
            .pass_tracker
            .evaluate_draw(&bound, &sampled, &written)?;
        if decision.end_pass {
            self.flush_pending_clear_packets()?;
            self.close_open_pass_packets()?;
        }
        if !reuse_upload {
            self.emit_draw_prep((buf, buf_new, cap), (pipe, pipe_new), vb_segments, vb_data)?;
        }
        if self.st.open_pass_target.is_none() {
            let clear_color = self.st.pending_clear.take().map(|(_, _, c)| c);
            let _ = self.push_packet(P::BeginRenderPass {
                target: img,
                width: t.width,
                height: t.height,
                clear_color,
            })?;
            self.st.open_pass_target = Some(img);
        }
        let _ = self.push_packet(P::DrawQuad {
            pipeline: pipe,
            vertex_buffer: buf,
            vertex_offset_bytes: 0,
            vertex_count: count,
            late_indirect: None,
        })?;
        Ok(())
    }

    fn emit_draw_prep(
        &mut self,
        buf_spec: (BufferHandle, bool, u64),
        pipe_spec: (viberden_types::PipelineHandle, bool),
        vb_segments: Vec<(GuestPAddr, ByteLen)>,
        vb_data: Vec<u8>,
    ) -> Result<(), E> {
        let (buf, buf_new, cap) = buf_spec;
        let (pipe, pipe_new) = pipe_spec;
        if buf_new {
            let _ = self.push_packet(P::CreateBuffer {
                handle: buf,
                size_bytes: cap,
                usage: BufferUsage::Vertex,
            })?;
        }
        if pipe_new {
            let _ = self.push_packet(P::CreatePipeline {
                handle: pipe,
                kind: PipelineKind::SyntheticColoredQuad,
            })?;
        }
        let packet_index = self.push_packet(P::UploadBuffer {
            buffer: buf,
            offset_bytes: 0,
            data: vb_data.into_boxed_slice(),
        })?;
        self.st.active_upload = Some(ActiveUploadProof {
            segments: vb_segments,
            packet_index,
        });
        Ok(())
    }

    fn handle_present(
        &mut self,
        frame_id: FrameId,
        layers: &[PresentLayer],
        fences: &[DepTicket],
    ) -> Result<(), E> {
        if !fences.is_empty() {
            return Err(E::UnsupportedRecord("Present(fences)"));
        }
        let (layer, address_space, gpu_va) = validate_present_layer(layers)?;
        let t = BoundTarget::new(gpu_va, layer.width, layer.height)?;
        let local_space = self.local_space(address_space)?;
        let segments = resolve_mapped_backing(
            self.gmmu(local_space)?,
            "present_layer",
            gpu_va,
            t.byte_len()?,
        )?;
        let key = ImageBackingKey {
            segments,
            width: t.width,
            height: t.height,
        };
        let Some(target) = self.lookup_image_handle(&key)? else {
            return Err(E::ResourceError("present of uninitialized image"));
        };
        if !self.st.initialized_images.contains(&target) {
            return Err(E::ResourceError("present of uninitialized image"));
        }
        if self.st.cpu_dirty_images.contains(&target) {
            return Err(E::UnsupportedRecord(
                "cpu write to cached image backing without upload support",
            ));
        }
        if self.st.pre_cut_images.contains(&target) {
            return Err(E::UnsupportedRecord(
                "record-from depends on pre-cut rendered image",
            ));
        }

        if frame_id <= self.st.last_presented_frame {
            return Err(E::NonMonotonicFrameId(
                frame_id,
                self.st.last_presented_frame,
            ));
        }
        self.flush_pending_clear_packets()?;
        self.close_open_pass_packets()?;
        self.st.pass_tracker.end_pass_explicit();
        self.st.active_upload = None;
        let frame_ord = self.current_frame_ordinal();
        let pkt = P::Present(Box::new(PresentPacket {
            frame_id,
            target,
            has_temporal_inputs: false,
            reset: false,
            guest_rect: layer.crop,
            transform: layer.transform,
            swapchain_width: layer.width,
            swapchain_height: layer.height,
            swapchain_format: layer.format,
            filter: self.present_filter,
        }));
        let _ = self.push_packet(pkt)?;
        self.budget
            .charge_bytes(to_u64(size_of::<ReplayFramePackets>()), frame_ord)?;
        self.st.last_presented_frame = frame_id;
        let packets = std::mem::take(&mut self.st.frame_packets);
        self.st
            .completed_frames
            .push(ReplayFramePackets { frame_id, packets });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_policy::PresentFilterMode;
    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, DepKind, DepTicket, DeviceAddr, FrameId,
        GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr, Platform, TitleId, WorkSeq,
    };

    use super::{ReplayLimits, ReplayOutcome, TraceReplaySession};
    use crate::pipeline::{MAX_TARGET_DIMENSION, PipelineError, QuadVertex, RenderPacket};
    use crate::synthetic::{
        SYNTHETIC_ENGINE_CLASS, build_synthetic_clear_quad_trace, encode_clear_color_words,
        encode_draw_quad_words, encode_quad_vertices_le, encode_set_target_words,
    };
    use crate::vrtrace::{
        AddressSpaceKind, EngineState, PixelFormat, PresentLayer, PresentTransform, SurfaceBacking,
        SurfaceMemoryLayout, SurfaceRect, VrTraceDocument, VrTraceLimits, VrTraceMetadata,
        VrTraceRecord, VrTraceWriter,
    };

    fn sp(idx: u32) -> AddressSpaceHandle {
        AddressSpaceHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn ch(idx: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn sample_meta(width: u32, height: u32) -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch1,
            title_id: TitleId::new(0x0100_0000_0000_0001),
            trace_revision: 1,
            producer_build: String::from("test-replay"),
            memory_layout: String::from("4gb"),
            effective_policies: String::from("read_trap=exact"),
            surface_width: width,
            surface_height: height,
        }
    }

    fn default_layer(space: AddressSpaceHandle, gpu_va: GpuVAddr, w: u32, h: u32) -> PresentLayer {
        PresentLayer {
            backing: SurfaceBacking::GpuVirtual {
                address_space: space,
                gpu_va,
            },
            layout: SurfaceMemoryLayout::Linear {
                stride_bytes: w.saturating_mul(4),
            },
            width: w,
            height: h,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            transform: PresentTransform::Identity,
        }
    }

    fn assert_render_pass_vuid(packets: &[RenderPacket]) {
        let mut in_pass = false;
        for pkt in packets {
            match pkt {
                RenderPacket::CreateBuffer { .. }
                | RenderPacket::CreateImage { .. }
                | RenderPacket::CreatePipeline { .. }
                | RenderPacket::UploadBuffer { .. }
                | RenderPacket::TemporalUpscale(_)
                | RenderPacket::Present(_) => {
                    assert!(!in_pass, "out-of-pass packet inside render pass: {pkt:?}");
                }
                RenderPacket::BeginRenderPass { .. } => {
                    assert!(!in_pass, "nested BeginRenderPass");
                    in_pass = true;
                }
                RenderPacket::DrawQuad { .. } => {
                    assert!(in_pass, "DrawQuad outside render pass");
                }
                RenderPacket::EndRenderPass => {
                    assert!(in_pass, "unmatched EndRenderPass");
                    in_pass = false;
                }
            }
        }
        assert!(!in_pass, "unclosed render pass at end of frame");
    }

    fn sample_quad_bytes(tag: f32) -> Vec<u8> {
        let v = [
            QuadVertex {
                pos_ndc: [-0.5, -0.5],
                color_rgba: [tag, 0.25, 0.5, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.5, -0.5],
                color_rgba: [0.25, tag, 0.5, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.5, 0.5],
                color_rgba: [0.25, 0.5, tag, 1.0],
            },
        ];
        encode_quad_vertices_le(&v)
    }

    fn map_pages(w: &mut VrTraceWriter, s: AddressSpaceHandle, pairs: &[(u64, u64)]) {
        for &(va, pa) in pairs {
            w.push_record(VrTraceRecord::GmmuMap {
                space: s,
                gpu_va: GpuVAddr::new(va),
                paddr: GuestPAddr::new(pa),
                len: ByteLen::new(GUEST_PAGE_SIZE),
            })
            .unwrap();
        }
    }

    fn build_discontinuous_doc(
        vb_bytes: &[u8],
        map_vb2: bool,
        unmap_target: bool,
        unmap_present: bool,
    ) -> VrTraceDocument {
        let mut w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(&mut w, s, &[(0x10_0000, 0x8000), (0x20_0000, 0x1_0000)]);
        if map_vb2 {
            map_pages(&mut w, s, &[(0x10_1000, 0x2000)]);
        }
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x8FD0), &vb_bytes[..48])
            .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x2000), &vb_bytes[48..])
            .unwrap();
        w.end_snapshot().unwrap();

        let mut init_words = Vec::new();
        init_words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8));
        init_words.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: init_words,
        })
        .unwrap();
        if unmap_target {
            w.push_record(VrTraceRecord::GmmuUnmap {
                space: s,
                gpu_va: GpuVAddr::new(0x20_0000),
                len: ByteLen::new(GUEST_PAGE_SIZE),
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(2),
            gpfifo_entries: Vec::new(),
            inline_words: encode_draw_quad_words(GpuVAddr::new(0x10_0FD0), 3).to_vec(),
        })
        .unwrap();
        if unmap_present {
            w.push_record(VrTraceRecord::GmmuUnmap {
                space: s,
                gpu_va: GpuVAddr::new(0x20_0000),
                len: ByteLen::new(GUEST_PAGE_SIZE),
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 8, 8)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn replay_enforces_out_of_pass_upload_for_single_draw_and_handle_reuse() {
        let def = ReplayLimits::default();
        let session = TraceReplaySession::new(def).unwrap();
        assert_eq!(session.limits(), def);

        let doc = build_synthetic_clear_quad_trace(3, 64, 32).unwrap();
        let outcome = session.replay_document(&doc).unwrap();
        assert_eq!(outcome.frames.len(), 3);
        assert_eq!(outcome.recorded_trace, None);
        for frame in &outcome.frames {
            assert_render_pass_vuid(&frame.packets);
        }

        let is_create = |p: &&RenderPacket| {
            matches!(
                p,
                RenderPacket::CreateImage { .. }
                    | RenderPacket::CreateBuffer { .. }
                    | RenderPacket::CreatePipeline { .. }
            )
        };
        assert_eq!(
            outcome.frames[0].packets.iter().filter(is_create).count(),
            3
        );
        assert_eq!(
            outcome.frames[1].packets.iter().filter(is_create).count(),
            0
        );

        let buf_size = outcome.frames[0]
            .packets
            .iter()
            .find_map(|p| match p {
                RenderPacket::CreateBuffer { size_bytes, .. } => Some(*size_bytes),
                _ => None,
            })
            .unwrap();
        assert_eq!(buf_size, 256);
    }

    #[test]
    fn replay_enforces_vuid_on_multi_draw_clear_after_draw_and_d1_d3() {
        let mut w = VrTraceWriter::new(sample_meta(16, 16), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(
            &mut w,
            s,
            &[
                (0x10_0000, 0x1000),
                (0x10_1000, 0x2000),
                (0x20_0000, 0x1_0000),
                (0x21_0000, 0x2_0000),
                (0x22_0000, 0x3_0000),
            ],
        );
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &sample_quad_bytes(0.25))
            .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x2000), &sample_quad_bytes(0.75))
            .unwrap();
        w.end_snapshot().unwrap();

        let mut f1 = Vec::new();
        f1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16));
        f1.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        f1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 16, 16));
        f1.extend_from_slice(&encode_clear_color_words([0.2, 0.3, 0.4, 1.0]));
        f1.extend_from_slice(&encode_clear_color_words([0.4, 0.5, 0.6, 1.0]));
        f1.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        f1.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_1000), 3));
        f1.extend_from_slice(&encode_clear_color_words([0.5, 0.6, 0.7, 1.0]));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: f1,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x21_0000), 16, 16)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();

        let res = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_render_pass_vuid(&res.frames[0].packets);
        // Clear(A)->Clear(B) + Clear(B)->Clear(B) = 2 repeated clears; Draw->Clear = 1 clear_after_draw;
        // Draw(B, vb1)->Draw(B, vb2) stays on target B (target_changed == 0) and splits once for
        // the required VB upload (transfer_upload == 1).
        assert_eq!(res.pass_counters.repeated_clear, 2);
        assert_eq!(res.pass_counters.clear_after_draw, 1);
        assert_eq!(res.pass_counters.target_changed, 0);
        assert_eq!(res.pass_counters.transfer_upload, 1);

        let begins: Vec<_> = res.frames[0]
            .packets
            .iter()
            .filter_map(|p| match p {
                RenderPacket::BeginRenderPass {
                    target,
                    clear_color,
                    ..
                } => Some((*target, *clear_color)),
                _ => None,
            })
            .collect();
        assert_eq!(begins.len(), 4);
        assert_eq!(begins[0].1, Some([0.1, 0.2, 0.3, 1.0]));
        assert_eq!(begins[1].1, Some([0.4, 0.5, 0.6, 1.0]));
        assert_eq!(begins[2].1, None);
        assert_eq!(begins[3].1, Some([0.5, 0.6, 0.7, 1.0]));
        assert_ne!(begins[0].0, begins[1].0);
    }

    #[test]
    fn replay_handles_clear_only_frame_and_clear_to_other_draw_flush() {
        let mut w = VrTraceWriter::new(sample_meta(16, 16), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(
            &mut w,
            s,
            &[
                (0x10_0000, 0x1000),
                (0x20_0000, 0x1_0000),
                (0x21_0000, 0x2_0000),
                (0x22_0000, 0x3_0000),
            ],
        );
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &sample_quad_bytes(0.25))
            .unwrap();
        w.end_snapshot().unwrap();

        let mut f1 = Vec::new();
        f1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 16, 16));
        f1.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        f1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16));
        f1.extend_from_slice(&encode_clear_color_words([0.7, 0.8, 0.9, 1.0]));
        f1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 16, 16));
        f1.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 12));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: f1,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 16, 16)],
            fences: Vec::new(),
        })
        .unwrap();

        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(2),
            gpfifo_entries: Vec::new(),
            inline_words: encode_clear_color_words([0.3, 0.4, 0.5, 1.0]).to_vec(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(2),
            layers: vec![default_layer(s, GpuVAddr::new(0x21_0000), 16, 16)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();

        let res = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_render_pass_vuid(&res.frames[0].packets);
        assert_render_pass_vuid(&res.frames[1].packets);
        // Clear(A) -> Draw(B) records target_changed == 1 (flush does not wipe PassTracker).
        assert_eq!(res.pass_counters.target_changed, 1);
        assert!(res.frames[0].packets.iter().any(|p| matches!(
            p,
            RenderPacket::CreateBuffer {
                size_bytes: 512,
                ..
            }
        )));
        let begins_f1 = res.frames[0]
            .packets
            .iter()
            .filter(|p| matches!(p, RenderPacket::BeginRenderPass { .. }))
            .count();
        assert_eq!(begins_f1, 3);
        assert_eq!(res.frames[1].packets.len(), 3);
        assert!(matches!(
            res.frames[1].packets[0],
            RenderPacket::BeginRenderPass {
                clear_color: Some(_),
                ..
            }
        ));
        assert_eq!(res.frames[1].packets[1], RenderPacket::EndRenderPass);
        assert!(matches!(res.frames[1].packets[2], RenderPacket::Present(_)));
    }

    #[test]
    fn replay_reassembles_discontinuous_multi_segment_vb_and_rejects_unmapped_spans() {
        let vb_bytes = sample_quad_bytes(0.5);
        assert_eq!(vb_bytes.len(), 72);

        let ok_res = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&build_discontinuous_doc(&vb_bytes, true, false, false))
            .unwrap();
        let uploaded = ok_res.frames[0]
            .packets
            .iter()
            .find_map(|p| match p {
                RenderPacket::UploadBuffer { data, .. } => Some(data.as_ref()),
                _ => None,
            })
            .unwrap();
        assert_eq!(uploaded, vb_bytes.as_slice());

        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&build_discontinuous_doc(&vb_bytes, false, false, false)),
            Err(PipelineError::UnmappedSpan(
                "vertex_buffer",
                GpuVAddr::new(0x10_0FD0),
                ByteLen::new(72)
            ))
        );
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&build_discontinuous_doc(&vb_bytes, true, true, false)),
            Err(PipelineError::UnmappedSpan(
                "draw_target",
                GpuVAddr::new(0x20_0000),
                ByteLen::new(256)
            ))
        );
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&build_discontinuous_doc(&vb_bytes, true, false, true)),
            Err(PipelineError::UnmappedSpan(
                "present_layer",
                GpuVAddr::new(0x20_0000),
                ByteLen::new(256)
            ))
        );
    }

    #[test]
    fn replay_isolates_multiple_channels_without_state_leakage() {
        let mut w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        let (s, c0, c1) = (sp(0), ch(0), ch(1));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(
            &mut w,
            s,
            &[
                (0x10_0000, 0x1000),
                (0x20_0000, 0x1_0000),
                (0x21_0000, 0x2_0000),
            ],
        );
        for c in [c0, c1] {
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
            w.push_record(VrTraceRecord::EngineState(Box::new(EngineState {
                channel: c,
                subchannel: 0,
                engine_class: SYNTHETIC_ENGINE_CLASS,
                qmd_addr: None,
                regs: Vec::new(),
                macro_ram: Vec::new(),
                macro_positions: Vec::new(),
            })))
            .unwrap();
        }
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &sample_quad_bytes(0.5))
            .unwrap();
        w.end_snapshot().unwrap();

        let mut c0_init = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        c0_init.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        let mut c1_init = encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8).to_vec();
        c1_init.extend_from_slice(&encode_clear_color_words([0.4, 0.5, 0.6, 1.0]));
        for (seq, c, words) in [
            (1, c0, c0_init),
            (2, c1, c1_init),
            (
                3,
                c0,
                encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3).to_vec(),
            ),
            (
                4,
                c1,
                encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3).to_vec(),
            ),
        ] {
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: c,
                work_seq: WorkSeq::new(seq),
                gpfifo_entries: Vec::new(),
                inline_words: words,
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x21_0000), 8, 8)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();

        let res = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_render_pass_vuid(&res.frames[0].packets);
        assert_eq!(res.pass_counters.target_changed, 2);
        let targets: Vec<_> = res.frames[0]
            .packets
            .iter()
            .filter_map(|p| match p {
                RenderPacket::BeginRenderPass { target, .. } => Some(*target),
                _ => None,
            })
            .collect();
        assert_eq!(targets.len(), 4);
        assert_ne!(targets[0], targets[1]);
        assert_eq!(targets[2], targets[0]);
        assert_eq!(targets[3], targets[1]);
    }

    #[test]
    fn replay_fails_closed_on_unsupported_records() {
        let mut smmu_w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        smmu_w
            .push_record(VrTraceRecord::AddressSpaceCreate {
                space: sp(0),
                kind: AddressSpaceKind::Smmu,
                address_bits: 32,
            })
            .unwrap();
        smmu_w.end_snapshot().unwrap();
        smmu_w.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&smmu_w.finish().unwrap()),
            Err(PipelineError::UnsupportedRecord("AddressSpaceCreate(Smmu)"))
        );

        let mut raw_sess = TraceReplaySession::new(ReplayLimits::default()).unwrap();
        let mut blobs = BTreeMap::new();
        let smmu_map = VrTraceRecord::SmmuMap {
            space: sp(0),
            device_va: DeviceAddr::new(0x1000),
            paddr: GuestPAddr::new(0x1000),
            len: ByteLen::new(GUEST_PAGE_SIZE),
        };
        let smmu_unmap = VrTraceRecord::SmmuUnmap {
            space: sp(0),
            device_va: DeviceAddr::new(0x1000),
            len: ByteLen::new(GUEST_PAGE_SIZE),
        };
        assert_eq!(
            raw_sess.apply_record(&smmu_map, &mut blobs),
            Err(PipelineError::UnsupportedRecord("SmmuMap"))
        );
        assert_eq!(
            raw_sess.apply_record(&smmu_unmap, &mut blobs),
            Err(PipelineError::UnsupportedRecord("SmmuUnmap"))
        );

        let stream_cases: [(&str, VrTraceRecord); 3] = [
            (
                "SemaphoreRegionChange",
                VrTraceRecord::SemaphoreRegionChange {
                    space: sp(0),
                    gpu_va: GpuVAddr::new(0x10_0000),
                    len: ByteLen::new(GUEST_PAGE_SIZE),
                    enabled: true,
                },
            ),
            (
                "ChannelResume",
                VrTraceRecord::ChannelResume {
                    channel: ch(0),
                    work_seq: WorkSeq::new(1),
                },
            ),
            (
                "GpuSubmit(gpfifo_entries)",
                VrTraceRecord::GpuSubmit {
                    channel: ch(0),
                    work_seq: WorkSeq::new(1),
                    gpfifo_entries: vec![0x1000],
                    inline_words: Vec::new(),
                },
            ),
        ];
        for (tag, bad_rec) in stream_cases {
            let mut w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: sp(0),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: ch(0),
                address_space: sp(0),
            })
            .unwrap();
            w.end_snapshot().unwrap();
            w.push_record(bad_rec).unwrap();
            w.push_record(VrTraceRecord::End).unwrap();
            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document(&w.finish().unwrap()),
                Err(PipelineError::UnsupportedRecord(tag))
            );
        }
    }

    #[test]
    fn replay_rejects_bad_subchannel_and_enforces_ram_packet_and_slot_caps() {
        let mut sub_w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        sub_w
            .push_record(VrTraceRecord::AddressSpaceCreate {
                space: sp(0),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        sub_w
            .push_record(VrTraceRecord::ChannelCreate {
                channel: ch(0),
                address_space: sp(0),
            })
            .unwrap();
        sub_w
            .push_record(VrTraceRecord::EngineState(Box::new(EngineState {
                channel: ch(0),
                subchannel: 1,
                engine_class: SYNTHETIC_ENGINE_CLASS,
                qmd_addr: None,
                regs: Vec::new(),
                macro_ram: Vec::new(),
                macro_positions: Vec::new(),
            })))
            .unwrap();
        sub_w.end_snapshot().unwrap();
        sub_w.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&sub_w.finish().unwrap()),
            Err(PipelineError::UnsupportedRecord(
                "EngineState subchannel != 0"
            ))
        );

        let valid_doc = build_synthetic_clear_quad_trace(1, 16, 16).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_guest_ram_bytes: 2048,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&valid_doc),
            Err(PipelineError::ReplayLimitExceeded(
                "max_guest_ram_bytes",
                4096,
                2048
            ))
        );
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_packets_per_frame: 7,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&valid_doc),
            Err(PipelineError::ReplayLimitExceeded(
                "max_packets_per_frame",
                8,
                7
            ))
        );

        let mut two_sp = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        for i in 0..2 {
            two_sp
                .push_record(VrTraceRecord::AddressSpaceCreate {
                    space: sp(i),
                    kind: AddressSpaceKind::Gmmu,
                    address_bits: 40,
                })
                .unwrap();
        }
        two_sp.end_snapshot().unwrap();
        two_sp.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_address_spaces: 1,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&two_sp.finish().unwrap()),
            Err(PipelineError::ReplayLimitExceeded(
                "max_address_spaces",
                2,
                1
            ))
        );
    }

    #[test]
    fn replay_fails_closed_on_unsupported_present_layers() {
        let base_layer = default_layer(sp(0), GpuVAddr::new(0x20_0000), 8, 8);
        let layer_cases: [(&str, Vec<PresentLayer>); 6] = [
            ("expected 1 present layer", Vec::new()),
            (
                "non-GpuVirtual backing",
                vec![PresentLayer {
                    backing: SurfaceBacking::GuestPhysical {
                        paddr: GuestPAddr::new(0x1_0000),
                    },
                    ..base_layer
                }],
            ),
            (
                "non-Linear layout",
                vec![PresentLayer {
                    layout: SurfaceMemoryLayout::TegraBlockLinear {
                        block_height_log2: 4,
                        block_depth_log2: 0,
                    },
                    ..base_layer
                }],
            ),
            (
                "non-tight linear stride",
                vec![PresentLayer {
                    layout: SurfaceMemoryLayout::Linear { stride_bytes: 64 },
                    ..base_layer
                }],
            ),
            (
                "unsupported pixel format",
                vec![PresentLayer {
                    format: PixelFormat::Bgra8Unorm,
                    ..base_layer
                }],
            ),
            (
                "unsupported transform",
                vec![PresentLayer {
                    transform: PresentTransform::FlipV,
                    ..base_layer
                }],
            ),
        ];
        for (reason, layers) in layer_cases {
            let mut lw = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
            lw.push_record(VrTraceRecord::AddressSpaceCreate {
                space: sp(0),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            map_pages(&mut lw, sp(0), &[(0x20_0000, 0x1_0000)]);
            lw.end_snapshot().unwrap();
            lw.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers,
                fences: Vec::new(),
            })
            .unwrap();
            lw.push_record(VrTraceRecord::End).unwrap();
            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document(&lw.finish().unwrap()),
                Err(PipelineError::UnsupportedPresentLayer(reason))
            );
        }
    }

    #[test]
    fn replay_rejects_oversized_present_layer_dims_and_present_fences() {
        // [B1] Oversized PresentLayer width or height (> MAX_TARGET_DIMENSION) fails closed.
        for (w, h) in [(MAX_TARGET_DIMENSION + 1, 1), (1, MAX_TARGET_DIMENSION + 1)] {
            let mut ow = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
            ow.push_record(VrTraceRecord::AddressSpaceCreate {
                space: sp(0),
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            ow.push_record(VrTraceRecord::GmmuMap {
                space: sp(0),
                gpu_va: GpuVAddr::new(0x20_0000),
                paddr: GuestPAddr::new(0x1_0000),
                len: ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(5)),
            })
            .unwrap();
            ow.end_snapshot().unwrap();
            ow.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![default_layer(sp(0), GpuVAddr::new(0x20_0000), w, h)],
                fences: Vec::new(),
            })
            .unwrap();
            ow.push_record(VrTraceRecord::End).unwrap();
            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document(&ow.finish().unwrap()),
                Err(PipelineError::InvalidTargetDimensions(w, h))
            );
        }

        // [B2] Non-empty Present fences fail closed instead of being silently discarded.
        let mut fw = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        fw.push_record(VrTraceRecord::AddressSpaceCreate {
            space: sp(0),
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(&mut fw, sp(0), &[(0x20_0000, 0x1_0000)]);
        fw.end_snapshot().unwrap();
        fw.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(sp(0), GpuVAddr::new(0x20_0000), 8, 8)],
            fences: vec![DepTicket {
                kind: DepKind::Syncpoint,
                id: 0,
                value: 1,
            }],
        })
        .unwrap();
        fw.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&fw.finish().unwrap()),
            Err(PipelineError::UnsupportedRecord("Present(fences)"))
        );
    }

    #[test]
    fn replay_remap_selects_effective_physical_backing_not_stale_va() {
        let mut w = VrTraceWriter::new(sample_meta(16, 16), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        // VA A (0x20_0000) -> PA P (0x1_0000); VA B (0x21_0000) -> PA Q (0x2_0000).
        map_pages(&mut w, s, &[(0x20_0000, 0x1_0000), (0x21_0000, 0x2_0000)]);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.end_snapshot().unwrap();

        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        let mut words = Vec::new();
        words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16));
        words.extend_from_slice(&encode_clear_color_words(red));
        words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 16, 16));
        words.extend_from_slice(&encode_clear_color_words(blue));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: words,
        })
        .unwrap();

        // Remap VA A -> PA Q (blue backing) and present VA A.
        w.push_record(VrTraceRecord::GmmuUnmap {
            space: s,
            gpu_va: GpuVAddr::new(0x20_0000),
            len: ByteLen::new(GUEST_PAGE_SIZE),
        })
        .unwrap();
        w.push_record(VrTraceRecord::GmmuMap {
            space: s,
            gpu_va: GpuVAddr::new(0x20_0000),
            paddr: GuestPAddr::new(0x2_0000),
            len: ByteLen::new(GUEST_PAGE_SIZE),
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 16, 16)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();

        let out = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_render_pass_vuid(&out.frames[0].packets);

        let cleared: Vec<_> = out.frames[0]
            .packets
            .iter()
            .filter_map(|p| match p {
                RenderPacket::BeginRenderPass {
                    target,
                    clear_color: Some(color),
                    ..
                } => Some((*target, *color)),
                _ => None,
            })
            .collect();
        assert_eq!(cleared.len(), 2);
        let (red_handle, blue_handle) = (cleared[0].0, cleared[1].0);
        assert_eq!(cleared[0].1, red);
        assert_eq!(cleared[1].1, blue);
        assert_ne!(red_handle, blue_handle);

        let present_target = out.frames[0]
            .packets
            .iter()
            .find_map(|p| match p {
                RenderPacket::Present(pkt) => Some(pkt.target),
                _ => None,
            })
            .unwrap();
        assert_eq!(present_target, blue_handle);
        assert_ne!(present_target, red_handle);
        let created_images = out.frames[0]
            .packets
            .iter()
            .filter(|p| matches!(p, RenderPacket::CreateImage { .. }))
            .count();
        assert_eq!(created_images, 2);
    }

    #[test]
    fn replay_aliases_same_space_cross_space_and_coalesced_maps_share_image_handle() {
        // 64x64 RGBA8 = 16 KiB = 4 guest pages.
        let mut w = VrTraceWriter::new(sample_meta(64, 64), VrTraceLimits::default()).unwrap();
        let (s0, s1, c0) = (sp(0), sp(1), ch(0));
        for s in [s0, s1] {
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        }
        let full = ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(4));
        let half = ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2));
        // s0 VA B -> PA Q (single map); s0 VA A -> PA Q (2 contiguous maps); s1 VA C -> PA Q.
        for (space, va, pa, len) in [
            (s0, 0x21_0000_u64, 0x4_0000_u64, full),
            (s0, 0x20_0000, 0x4_0000, half),
            (s0, 0x20_2000, 0x4_2000, half),
            (s1, 0x30_0000, 0x4_0000, full),
        ] {
            w.push_record(VrTraceRecord::GmmuMap {
                space,
                gpu_va: GpuVAddr::new(va),
                paddr: GuestPAddr::new(pa),
                len,
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c0,
            address_space: s0,
        })
        .unwrap();
        w.end_snapshot().unwrap();

        for (seq, clear_va, clear_color, present_space, present_va) in [
            (
                1_u64,
                0x21_0000_u64,
                [0.2, 0.4, 0.6, 1.0],
                s0,
                0x20_0000_u64,
            ),
            (2, 0x20_0000, [0.3, 0.5, 0.7, 1.0], s1, 0x30_0000),
        ] {
            let mut words = encode_set_target_words(GpuVAddr::new(clear_va), 64, 64).to_vec();
            words.extend_from_slice(&encode_clear_color_words(clear_color));
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: c0,
                work_seq: WorkSeq::new(seq),
                gpfifo_entries: Vec::new(),
                inline_words: words,
            })
            .unwrap();
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(seq),
                layers: vec![default_layer(
                    present_space,
                    GpuVAddr::new(present_va),
                    64,
                    64,
                )],
                fences: Vec::new(),
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::End).unwrap();

        let out = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_eq!(out.frames.len(), 2);

        let clear1 = out.frames[0]
            .packets
            .iter()
            .find_map(|p| match p {
                RenderPacket::BeginRenderPass { target, .. } => Some(*target),
                _ => None,
            })
            .unwrap();
        for frame in &out.frames {
            let presented = frame
                .packets
                .iter()
                .find_map(|p| match p {
                    RenderPacket::Present(pkt) => Some(pkt.target),
                    _ => None,
                })
                .unwrap();
            assert_eq!(presented, clear1);
        }
        let total_creates = out
            .frames
            .iter()
            .flat_map(|f| f.packets.iter())
            .filter(|p| matches!(p, RenderPacket::CreateImage { .. }))
            .count();
        assert_eq!(total_creates, 1);
    }

    #[test]
    fn replay_rejects_partial_or_mismatched_physical_image_backing_overlap() {
        // Case 1: 64x64 (16 KiB) at PA Q, then 32x32 (4 KiB) at same base PA Q.
        // Case 2: 64x64 (16 KiB) at PA Q, then 32x32 (4 KiB) shifted to PA Q + 4 KiB.
        // Case 3: 64x64 (16 KiB) at PA Q, then Present 32x32 at PA Q.
        for (second_va, second_via_present) in [
            (GpuVAddr::new(0x20_0000), false),
            (GpuVAddr::new(0x20_1000), false),
            (GpuVAddr::new(0x20_0000), true),
        ] {
            let mut w = VrTraceWriter::new(sample_meta(64, 64), VrTraceLimits::default()).unwrap();
            let (s, c) = (sp(0), ch(0));
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            w.push_record(VrTraceRecord::GmmuMap {
                space: s,
                gpu_va: GpuVAddr::new(0x20_0000),
                paddr: GuestPAddr::new(0x4_0000),
                len: ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(4)),
            })
            .unwrap();
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
            w.end_snapshot().unwrap();

            let mut words = encode_set_target_words(GpuVAddr::new(0x20_0000), 64, 64).to_vec();
            words.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
            if !second_via_present {
                words.extend_from_slice(&encode_set_target_words(second_va, 32, 32));
                words.extend_from_slice(&encode_clear_color_words([0.4, 0.5, 0.6, 1.0]));
            }
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: c,
                work_seq: WorkSeq::new(1),
                gpfifo_entries: Vec::new(),
                inline_words: words,
            })
            .unwrap();
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![default_layer(s, second_va, 32, 32)],
                fences: Vec::new(),
            })
            .unwrap();
            w.push_record(VrTraceRecord::End).unwrap();

            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document(&w.finish().unwrap()),
                Err(PipelineError::ResourceError(
                    "overlapping physical image backing"
                ))
            );
        }
    }

    #[test]
    fn replay_rejects_present_and_draw_on_uninitialized_image() {
        // 1. Present of an image that was never cleared fails closed.
        let mut pw = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        pw.push_record(VrTraceRecord::AddressSpaceCreate {
            space: sp(0),
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(&mut pw, sp(0), &[(0x20_0000, 0x1_0000)]);
        pw.end_snapshot().unwrap();
        pw.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(sp(0), GpuVAddr::new(0x20_0000), 8, 8)],
            fences: Vec::new(),
        })
        .unwrap();
        pw.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&pw.finish().unwrap()),
            Err(PipelineError::ResourceError(
                "present of uninitialized image"
            ))
        );

        // 2. DrawQuad on an image never cleared (with or without a prior clear on another target).
        for clear_other_first in [false, true] {
            let mut dw = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
            let (s, c) = (sp(0), ch(0));
            dw.push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            map_pages(
                &mut dw,
                s,
                &[
                    (0x10_0000, 0x1000),
                    (0x20_0000, 0x1_0000),
                    (0x21_0000, 0x2_0000),
                ],
            );
            dw.push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
            dw.push_snapshot_memory(GuestPAddr::new(0x1000), &sample_quad_bytes(0.5))
                .unwrap();
            dw.end_snapshot().unwrap();

            let mut words = Vec::new();
            if clear_other_first {
                words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8));
                words.extend_from_slice(&encode_clear_color_words([0.2, 0.3, 0.4, 1.0]));
            }
            words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8));
            words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
            dw.push_record(VrTraceRecord::GpuSubmit {
                channel: c,
                work_seq: WorkSeq::new(1),
                gpfifo_entries: Vec::new(),
                inline_words: words,
            })
            .unwrap();
            dw.push_record(VrTraceRecord::End).unwrap();
            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document(&dw.finish().unwrap()),
                Err(PipelineError::ResourceError(
                    "draw on uninitialized target image"
                ))
            );
        }
    }

    fn seed_single_target_writer() -> VrTraceWriter {
        let mut w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(&mut w, s, &[(0x10_0000, 0x1000), (0x20_0000, 0x1_0000)]);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &sample_quad_bytes(0.5))
            .unwrap();
        w.end_snapshot().unwrap();
        w
    }

    fn push_submit(w: &mut VrTraceWriter, seq: u64, words: Vec<u32>) {
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: ch(0),
            work_seq: WorkSeq::new(seq),
            gpfifo_entries: Vec::new(),
            inline_words: words,
        })
        .unwrap();
    }

    fn push_present(w: &mut VrTraceWriter, frame: u64) {
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(frame),
            layers: vec![default_layer(sp(0), GpuVAddr::new(0x20_0000), 8, 8)],
            fences: Vec::new(),
        })
        .unwrap();
    }

    fn push_cpu_write(w: &mut VrTraceWriter, seq: u64, paddr: u64, bytes: Vec<u8>) {
        w.push_record(VrTraceRecord::CpuWrite {
            work_seq: WorkSeq::new(seq),
            paddr: GuestPAddr::new(paddr),
            bytes,
        })
        .unwrap();
    }

    fn clear_target_words() -> Vec<u32> {
        let mut v = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        v.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        v
    }

    fn draw_target_words() -> Vec<u32> {
        let mut v = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        v.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        v
    }

    #[test]
    fn replay_fails_closed_on_cpu_write_overlapping_cached_image_until_reclear() {
        let expected_err = PipelineError::UnsupportedRecord(
            "cpu write to cached image backing without upload support",
        );

        // 1. Audit reproduction: Clear -> Present -> CpuWrite(full image) -> Present fails closed.
        let mut w1 = seed_single_target_writer();
        push_submit(&mut w1, 1, clear_target_words());
        push_present(&mut w1, 1);
        push_cpu_write(&mut w1, 2, 0x1_0000, vec![0xAA; 8 * 8 * 4]);
        push_present(&mut w1, 2);
        w1.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&w1.finish().unwrap()),
            Err(expected_err.clone())
        );

        // 2a. Dirty DrawQuad (both with and without pending_clear) fails in handle_draw itself:
        //     re-clearing *after* DrawQuad ensures handle_present cannot mask a broken handle_draw.
        for with_pending_clear in [true, false] {
            let mut w = seed_single_target_writer();
            push_submit(&mut w, 1, clear_target_words());
            if !with_pending_clear {
                push_present(&mut w, 1);
            }
            push_cpu_write(&mut w, 2, 0x1_00FF, vec![0x55]);
            push_submit(&mut w, 3, draw_target_words());
            push_submit(&mut w, 4, clear_target_words());
            push_present(&mut w, if with_pending_clear { 1 } else { 2 });
            w.push_record(VrTraceRecord::End).unwrap();
            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document(&w.finish().unwrap()),
                Err(expected_err.clone())
            );
        }

        // 2b. Pending clear followed by overlapping CpuWrite + Present (without DrawQuad) fails closed.
        let mut w2b = seed_single_target_writer();
        push_submit(&mut w2b, 1, clear_target_words());
        push_cpu_write(&mut w2b, 2, 0x1_00FF, vec![0x55]);
        push_present(&mut w2b, 1);
        w2b.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&w2b.finish().unwrap()),
            Err(expected_err)
        );

        // 3. Re-clearing after CpuWrite clears the dirty mark and succeeds.
        let mut w3 = seed_single_target_writer();
        push_submit(&mut w3, 1, clear_target_words());
        push_present(&mut w3, 1);
        push_cpu_write(&mut w3, 2, 0x1_0000, vec![0xFF; 16]);
        push_submit(&mut w3, 3, clear_target_words());
        push_present(&mut w3, 2);
        w3.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&w3.finish().unwrap())
                .unwrap()
                .frames
                .len(),
            2
        );

        // 4. Disjoint adjacent CpuWrites (ending at 0x1_0000 and starting at 0x1_0100) do not dirty.
        let mut w4 = seed_single_target_writer();
        push_submit(&mut w4, 1, clear_target_words());
        push_present(&mut w4, 1);
        push_cpu_write(&mut w4, 2, 0x0_FFF8, vec![0x22; 8]);
        push_cpu_write(&mut w4, 3, 0x1_0100, vec![0x11; 8]);
        push_submit(&mut w4, 4, draw_target_words());
        push_present(&mut w4, 2);
        w4.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&w4.finish().unwrap())
                .unwrap()
                .frames
                .len(),
            2
        );
    }

    #[test]
    fn replay_record_from_fails_closed_on_cpu_write_after_reclear() {
        let mut w = seed_single_target_writer();
        push_submit(&mut w, 1, clear_target_words());
        push_present(&mut w, 1);
        push_submit(&mut w, 2, clear_target_words());
        push_cpu_write(&mut w, 3, 0x1_0000, vec![0x99; 4]);
        push_present(&mut w, 2);
        w.push_record(VrTraceRecord::End).unwrap();

        let cfg = crate::replay::RecordFromConfig {
            from_frame: std::num::NonZeroU64::new(2).unwrap(),
            producer_build: String::from("test-build"),
        };
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_from(&w.finish().unwrap(), &cfg),
            Err(PipelineError::UnsupportedRecord(
                "cpu write to cached image backing without upload support"
            ))
        );
    }

    #[test]
    fn replay_rejects_self_overlapping_image_backing_and_preserves_valid_gmmu_aliases() {
        let build_64x32 = |maps: &[(u64, u64)], present_va: u64| -> VrTraceDocument {
            let mut w = VrTraceWriter::new(sample_meta(64, 32), VrTraceLimits::default()).unwrap();
            let (s, c) = (sp(0), ch(0));
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            map_pages(&mut w, s, maps);
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
            w.end_snapshot().unwrap();
            let mut words = encode_set_target_words(GpuVAddr::new(0x20_0000), 64, 32).to_vec();
            words.extend_from_slice(&encode_clear_color_words([0.2, 0.4, 0.6, 1.0]));
            push_submit(&mut w, 1, words);
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![default_layer(s, GpuVAddr::new(present_va), 64, 32)],
                fences: Vec::new(),
            })
            .unwrap();
            w.push_record(VrTraceRecord::End).unwrap();
            w.finish().unwrap()
        };

        // 1. Audit B4 repro: 64x32 RGBA8 (8 KiB = 2 pages) with both virtual pages -> 0x10000.
        let self_overlap = build_64x32(&[(0x20_0000, 0x1_0000), (0x20_1000, 0x1_0000)], 0x20_0000);
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&self_overlap),
            Err(PipelineError::ResourceError(
                "self-overlapping physical image backing"
            ))
        );

        // 2. Positive control: contiguous distinct pages (0x10000, 0x11000).
        let contiguous = build_64x32(&[(0x20_0000, 0x1_0000), (0x20_1000, 0x1_1000)], 0x20_0000);
        let out_contig = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&contiguous)
            .unwrap();
        assert_eq!(out_contig.frames.len(), 1);

        // 3. Positive control: discontinuous descending physical pages + valid GMMU alias for Present.
        let discont_alias = build_64x32(
            &[
                (0x20_0000, 0x1_5000),
                (0x20_1000, 0x1_0000),
                (0x40_0000, 0x1_5000),
                (0x40_1000, 0x1_0000),
            ],
            0x40_0000,
        );
        let out_alias = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&discont_alias)
            .unwrap();
        assert_eq!(out_alias.frames.len(), 1);
        let create_count = out_alias.frames[0]
            .packets
            .iter()
            .filter(|p| matches!(p, RenderPacket::CreateImage { .. }))
            .count();
        assert_eq!(create_count, 1);
    }

    #[test]
    fn replay_rejects_vertex_buffer_aliasing_gpu_produced_image() {
        let expected_err = PipelineError::UnsupportedRecord(
            "vertex buffer aliases gpu-produced image backing without readback support",
        );

        // 1. VB aliases target A while target A only has a pending clear (not yet flushed).
        let mut w_pending =
            VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w_pending
            .push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        map_pages(
            &mut w_pending,
            s,
            &[(0x20_0000, 0x1_0000), (0x50_0000, 0x1_0000)],
        );
        w_pending
            .push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
        w_pending
            .push_snapshot_memory(GuestPAddr::new(0x1_0000), &sample_quad_bytes(0.5))
            .unwrap();
        w_pending.end_snapshot().unwrap();
        let mut words_pending = clear_target_words();
        words_pending.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x50_0000), 3));
        push_submit(&mut w_pending, 1, words_pending);
        push_present(&mut w_pending, 1);
        w_pending.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&w_pending.finish().unwrap()),
            Err(expected_err.clone())
        );

        // 2. Multi-page VB where page 1 is normal RAM and page 2 aliases flushed GPU image A.
        let mut w_cross = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        w_cross
            .push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        map_pages(
            &mut w_cross,
            s,
            &[
                (0x10_0000, 0x1000),
                (0x10_1000, 0x1_0000),
                (0x20_0000, 0x1_0000),
                (0x21_0000, 0x2_0000),
            ],
        );
        w_cross
            .push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
        w_cross.end_snapshot().unwrap();
        push_submit(&mut w_cross, 1, clear_target_words());
        push_present(&mut w_cross, 1);
        let mut draw_b = encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8).to_vec();
        draw_b.extend_from_slice(&encode_clear_color_words([0.5, 0.5, 0.5, 1.0]));
        // 3 vertices = 72 bytes starting at 0x10_0FE8 crosses into 0x10_1000 (image A at 0x1_0000).
        draw_b.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0FE8), 3));
        push_submit(&mut w_cross, 2, draw_b);
        w_cross.push_record(VrTraceRecord::End).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&w_cross.finish().unwrap()),
            Err(expected_err)
        );
    }

    #[test]
    fn replay_preserves_adjacent_and_aliased_non_image_vertex_buffers() {
        let (s, c) = (sp(0), ch(0));
        let mut w_ok = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        w_ok.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(
            &mut w_ok,
            s,
            &[
                (0x10_0000, 0x1000),
                (0x60_0000, 0x1000),
                (0x20_0000, 0x1_0000),
            ],
        );
        w_ok.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        let quad = sample_quad_bytes(0.75);
        w_ok.push_snapshot_memory(GuestPAddr::new(0x1000), &quad)
            .unwrap();
        w_ok.push_snapshot_memory(GuestPAddr::new(0x1_0100), &quad)
            .unwrap();
        w_ok.end_snapshot().unwrap();
        let mut ok_words = clear_target_words();
        // Adjacent touching right after 8x8 image (`[0x1_0000, 0x1_0100)`) and aliased non-image VA.
        ok_words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x20_0100), 3));
        ok_words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x60_0000), 3));
        push_submit(&mut w_ok, 1, ok_words);
        push_present(&mut w_ok, 1);
        w_ok.push_record(VrTraceRecord::End).unwrap();
        let out = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w_ok.finish().unwrap())
            .unwrap();
        assert_eq!(out.frames.len(), 1);
        let uploads: Vec<&[u8]> = out.frames[0]
            .packets
            .iter()
            .filter_map(|p| match p {
                RenderPacket::UploadBuffer { data, .. } => Some(data.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(uploads, vec![quad.as_slice(), quad.as_slice()]);
    }

    #[test]
    fn replay_session_carries_present_filter_by_value_into_present_packet() {
        let doc = build_synthetic_clear_quad_trace(1, 16, 16).unwrap();

        let default_sess = TraceReplaySession::new(ReplayLimits::default()).unwrap();
        assert_eq!(default_sess.present_filter(), PresentFilterMode::Bilinear);
        let default_out = default_sess.replay_document(&doc).unwrap();

        let nearest_sess = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .with_present_filter(PresentFilterMode::Nearest);
        assert_eq!(nearest_sess.present_filter(), PresentFilterMode::Nearest);
        let nearest_out = nearest_sess.replay_document(&doc).unwrap();

        let extract_filter = |out: &ReplayOutcome| {
            out.frames[0]
                .packets
                .iter()
                .find_map(|p| match p {
                    RenderPacket::Present(pkt) => Some(pkt.filter),
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(extract_filter(&default_out), PresentFilterMode::Bilinear);
        assert_eq!(extract_filter(&nearest_out), PresentFilterMode::Nearest);
    }

    #[test]
    fn c1_identical_compatible_draws_reuse_upload_and_preserve_single_pass() {
        let mut w = VrTraceWriter::new(sample_meta(16, 16), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(&mut w, s, &[(0x10_0000, 0x1000), (0x20_0000, 0x1_0000)]);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        let quad = sample_quad_bytes(0.5);
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &quad)
            .unwrap();
        w.end_snapshot().unwrap();

        let mut words = Vec::new();
        words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16));
        words.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
        words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: words,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 16, 16)],
            fences: Vec::new(),
        })
        .unwrap();
        // Frame 2 must not reuse Frame 1's upload proof across frame boundaries.
        let mut f2 = Vec::new();
        f2.extend_from_slice(&encode_clear_color_words([0.1, 0.1, 0.1, 1.0]));
        f2.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(2),
            gpfifo_entries: Vec::new(),
            inline_words: f2,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(2),
            layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 16, 16)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();

        let res = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_render_pass_vuid(&res.frames[0].packets);
        assert_render_pass_vuid(&res.frames[1].packets);
        assert_eq!(res.pass_counters.transfer_upload, 0);
        assert_eq!(res.pass_counters.target_changed, 0);
        let count_pkt = |pkts: &[RenderPacket], f: fn(&RenderPacket) -> bool| {
            pkts.iter().filter(|p| f(p)).count()
        };
        assert_eq!(
            count_pkt(&res.frames[0].packets, |p| matches!(
                p,
                RenderPacket::UploadBuffer { .. }
            )),
            1
        );
        assert_eq!(
            count_pkt(&res.frames[0].packets, |p| matches!(
                p,
                RenderPacket::BeginRenderPass { .. }
            )),
            1
        );
        assert_eq!(
            count_pkt(&res.frames[0].packets, |p| matches!(
                p,
                RenderPacket::DrawQuad { .. }
            )),
            2
        );
        assert_eq!(
            count_pkt(&res.frames[1].packets, |p| matches!(
                p,
                RenderPacket::UploadBuffer { .. }
            )),
            1
        );
        // 3 draws total across 1 cached image with 1 physical segment each.
        assert_eq!(res.vb_alias_scan_stats.checks, 3);
        assert_eq!(res.vb_alias_scan_stats.images_scanned, 3);
        assert_eq!(res.vb_alias_scan_stats.segments_compared, 3);
    }

    #[test]
    fn c1_same_va_edit_remap_and_larger_read_invalidate_upload_proof_and_reupload() {
        let make_doc = |mode: u8| {
            let mut w = VrTraceWriter::new(sample_meta(16, 16), VrTraceLimits::default()).unwrap();
            let (s, c) = (sp(0), ch(0));
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
            map_pages(&mut w, s, &[(0x10_0000, 0x1000), (0x20_0000, 0x1_0000)]);
            w.push_record(VrTraceRecord::ChannelCreate {
                channel: c,
                address_space: s,
            })
            .unwrap();
            let q1 = sample_quad_bytes(0.2);
            let q2 = sample_quad_bytes(0.9);
            w.push_snapshot_memory(GuestPAddr::new(0x1000), &q1)
                .unwrap();
            w.push_snapshot_memory(GuestPAddr::new(0x1048), &q2)
                .unwrap();
            w.push_snapshot_memory(GuestPAddr::new(0x2000), &q1)
                .unwrap();
            w.end_snapshot().unwrap();

            let mut sub1 = Vec::new();
            sub1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 16, 16));
            sub1.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
            sub1.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: c,
                work_seq: WorkSeq::new(1),
                gpfifo_entries: Vec::new(),
                inline_words: sub1,
            })
            .unwrap();

            let second_count = match mode {
                0 => {
                    // CpuWrite mutates bytes at same VA & physical page.
                    w.push_record(VrTraceRecord::CpuWrite {
                        work_seq: WorkSeq::new(1),
                        paddr: GuestPAddr::new(0x1000),
                        bytes: q2,
                    })
                    .unwrap();
                    3
                }
                1 => {
                    // GmmuMap remaps same VA to different physical page (even with identical bytes!).
                    map_pages(&mut w, s, &[(0x10_0000, 0x2000)]);
                    3
                }
                _ => {
                    // Larger read (6 verts = 144 B, same rounded cap=256 and BufferHandle).
                    6
                }
            };
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: c,
                work_seq: WorkSeq::new(2),
                gpfifo_entries: Vec::new(),
                inline_words: encode_draw_quad_words(GpuVAddr::new(0x10_0000), second_count)
                    .to_vec(),
            })
            .unwrap();
            w.push_record(VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 16, 16)],
                fences: Vec::new(),
            })
            .unwrap();
            w.push_record(VrTraceRecord::End).unwrap();
            w.finish().unwrap()
        };

        for mode in 0..3_u8 {
            let res = TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&make_doc(mode))
                .unwrap();
            assert_render_pass_vuid(&res.frames[0].packets);
            let uploads: Vec<usize> = res.frames[0]
                .packets
                .iter()
                .filter_map(|p| match p {
                    RenderPacket::UploadBuffer { data, .. } => Some(data.len()),
                    _ => None,
                })
                .collect();
            let expected_lens = if mode == 2 {
                vec![72, 144]
            } else {
                vec![72, 72]
            };
            assert_eq!(uploads, expected_lens, "mode={mode}");
            assert_eq!(res.pass_counters.transfer_upload, 1, "mode={mode}");
            assert_eq!(res.pass_counters.target_changed, 0, "mode={mode}");
        }
    }

    #[test]
    fn c1_target_change_with_upload_counts_only_target_changed() {
        let mut w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(
            &mut w,
            s,
            &[
                (0x10_0000, 0x1000),
                (0x10_1000, 0x2000),
                (0x20_0000, 0x1_0000),
                (0x21_0000, 0x2_0000),
            ],
        );
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &sample_quad_bytes(0.3))
            .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x2000), &sample_quad_bytes(0.8))
            .unwrap();
        w.end_snapshot().unwrap();

        let mut words = Vec::new();
        words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8));
        words.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
        words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8));
        words.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 0.0, 1.0]));
        words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
        words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8));
        words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_1000), 3));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: words,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x21_0000), 8, 8)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let res = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&w.finish().unwrap())
            .unwrap();
        assert_render_pass_vuid(&res.frames[0].packets);
        assert_eq!(res.pass_counters.target_changed, 1);
        assert_eq!(res.pass_counters.transfer_upload, 0);
    }

    #[test]
    fn c1_back_consume_gpu_op_enforces_feedback_secondary_reads_and_unbound_write() {
        use crate::pipeline::{GpuOp, GpuOpKind, GpuVAddrRange};

        let (s, c) = (sp(0), ch(0));
        let mut sess = TraceReplaySession::new(ReplayLimits::default()).unwrap();
        sess.handle_space_create(s, AddressSpaceKind::Gmmu, 40)
            .unwrap();
        let local_sp = sess.local_space(s).unwrap();
        let g = sess.gmmu_mut(local_sp).unwrap();
        for (va, pa) in [
            (0x10_0000, 0x1000),
            (0x11_0000, 0x2000),
            (0x20_0000, 0x1_0000),
            (0x21_0000, 0x2_0000),
        ] {
            g.map(
                GpuVAddr::new(va),
                GuestPAddr::new(pa),
                ByteLen::new(GUEST_PAGE_SIZE),
            )
            .unwrap();
        }
        let quad = sample_quad_bytes(0.4);
        sess.ram.write(GuestPAddr::new(0x1000), &quad).unwrap();
        let target_rng = GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(256)).unwrap();
        let other_rng = GpuVAddrRange::new(GpuVAddr::new(0x21_0000), ByteLen::new(256)).unwrap();
        let extra_buf = GpuVAddrRange::new(GpuVAddr::new(0x11_0000), ByteLen::new(64)).unwrap();
        let vb_rng = GpuVAddrRange::new(GpuVAddr::new(0x10_0000), ByteLen::new(72)).unwrap();
        let mk_clear = |va, rng, ws| GpuOp {
            work_seq: WorkSeq::new(ws),
            channel: c,
            reads: Vec::new(),
            bound_attachments: vec![rng],
            actually_written_attachments: vec![rng],
            guest_memory_writes: vec![rng],
            kind: GpuOpKind::ClearColor {
                target: GpuVAddr::new(va),
                width: 8,
                height: 8,
                color_rgba: [0.0, 0.0, 0.0, 1.0],
            },
        };
        sess.consume_gpu_op(local_sp, &mk_clear(0x21_0000, other_rng, 1))
            .unwrap();
        sess.consume_gpu_op(local_sp, &mk_clear(0x20_0000, target_rng, 2))
            .unwrap();

        let draw_write = GpuOp {
            work_seq: WorkSeq::new(3),
            channel: c,
            reads: vec![vb_rng, other_rng, extra_buf],
            bound_attachments: vec![target_rng],
            actually_written_attachments: vec![target_rng],
            guest_memory_writes: vec![target_rng],
            kind: GpuOpKind::DrawQuad {
                target: GpuVAddr::new(0x20_0000),
                width: 8,
                height: 8,
                vertex_gpu_va: GpuVAddr::new(0x10_0000),
                vertex_count: 3,
            },
        };
        // Reading a secondary image (`other_rng`) or non-image mapped buffer must not falsely
        // collide with the primary written attachment (`target_rng`).
        sess.consume_gpu_op(local_sp, &draw_write).unwrap();
        sess.consume_gpu_op(local_sp, &draw_write).unwrap();
        assert_eq!(sess.st.pass_tracker.counters().sample_after_write_color, 0);

        // Sampling the written primary attachment breaks with `SampleAfterWriteColor`.
        let draw_feedback = GpuOp {
            reads: vec![vb_rng, target_rng],
            ..draw_write.clone()
        };
        sess.consume_gpu_op(local_sp, &draw_feedback).unwrap();
        assert_eq!(sess.st.pass_tracker.counters().sample_after_write_color, 1);
        assert_eq!(sess.st.pass_tracker.counters().transfer_upload, 0);

        // Writing a secondary cached image not present in `bound_attachments` fails closed.
        let unbound_secondary = GpuOp {
            actually_written_attachments: vec![other_rng],
            ..draw_write
        };
        assert!(matches!(
            sess.consume_gpu_op(local_sp, &unbound_secondary),
            Err(PipelineError::UnboundAttachmentWrite(_))
        ));
    }

    #[test]
    fn c1_active_upload_proof_rejects_every_mismatch_axis() {
        use viberden_types::BufferHandle;

        let buf_a = BufferHandle::from_raw_parts(0, 1).unwrap();
        let buf_b = BufferHandle::from_raw_parts(1, 1).unwrap();
        let proof_segments = vec![(GuestPAddr::new(0x1000), ByteLen::new(4))];
        let pkts = vec![RenderPacket::UploadBuffer {
            buffer: buf_a,
            offset_bytes: 16,
            data: vec![1, 2, 3, 4].into_boxed_slice(),
        }];
        let proof = super::ActiveUploadProof {
            segments: proof_segments.clone(),
            packet_index: 0,
        };
        assert!(proof.matches(buf_a, 16, &proof_segments, &pkts, &[1, 2, 3, 4]));
        assert!(!proof.matches(buf_b, 16, &proof_segments, &pkts, &[1, 2, 3, 4]));
        assert!(!proof.matches(buf_a, 0, &proof_segments, &pkts, &[1, 2, 3, 4]));
        assert!(!proof.matches(buf_a, 16, &proof_segments, &pkts, &[1, 2, 3]));
        assert!(!proof.matches(buf_a, 16, &proof_segments, &pkts, &[1, 2, 3, 9]));
        assert!(!proof.matches(
            buf_a,
            16,
            &[(GuestPAddr::new(0x2000), ByteLen::new(4))],
            &pkts,
            &[1, 2, 3, 4]
        ));
        assert!(!proof.matches(buf_a, 16, &proof_segments, &[], &[1, 2, 3, 4]));
        assert!(proof.matches_metadata(buf_a, 16, &proof_segments, &pkts, 4));
        assert!(!proof.matches_metadata(buf_b, 16, &proof_segments, &pkts, 4));
        assert!(!proof.matches_metadata(buf_a, 0, &proof_segments, &pkts, 4));
        assert!(!proof.matches_metadata(buf_a, 16, &proof_segments, &pkts, 3));
        assert!(!proof.matches_metadata(
            buf_a,
            16,
            &[(GuestPAddr::new(0x2000), ByteLen::new(4))],
            &pkts,
            4
        ));
        assert!(!proof.matches_metadata(buf_a, 16, &proof_segments, &[], 4));
    }

    #[test]
    fn c9_p4_prefix_replay_and_total_materialization_ceilings_fail_closed() {
        use std::num::NonZeroU64;

        use crate::vrtrace::{VrTraceCodec, decode_trace, encode_trace};

        let doc1 = build_synthetic_clear_quad_trace(1, 32, 32).unwrap();
        let doc10 = build_synthetic_clear_quad_trace(10, 32, 32).unwrap();
        let nz = |v: u64| NonZeroU64::new(v).unwrap();

        // 1. Prefix `--frames 1` on 10-frame trace generates identical packets & bytes as 1-frame trace,
        //    and exact `--frames N == total` succeeds with all 10 frames.
        let out_one = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc1)
            .unwrap();
        let out_prefix = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_prefix(&doc10, Some(nz(1)))
            .unwrap();
        assert_eq!(out_prefix.frames, out_one.frames);
        assert_eq!(
            out_prefix.materialized_packets,
            out_one.materialized_packets
        );
        assert_eq!(out_prefix.materialized_bytes, out_one.materialized_bytes);
        assert!(out_one.materialized_packets > 0);
        assert!(out_one.materialized_bytes > 0);
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_prefix(&doc10, Some(nz(10)))
                .unwrap()
                .frames
                .len(),
            10
        );

        // 2. `--frames N > total` fails closed BEFORE materializing packets (even with max_total_packets=1).
        let tiny_cap = ReplayLimits {
            max_total_packets: 1,
            max_total_materialized_bytes: 1,
            ..ReplayLimits::default()
        };
        assert_eq!(
            TraceReplaySession::new(tiny_cap)
                .unwrap()
                .replay_document_prefix(&doc10, Some(nz(11))),
            Err(PipelineError::FrameLimitExceedsTrace(11, 10))
        );

        // 3. Exact limit vs limit-1 on max_total_packets across many frames.
        let full10 = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc10)
            .unwrap();
        let total_pkts = usize::try_from(full10.materialized_packets).unwrap();
        let total_bytes = usize::try_from(full10.materialized_bytes).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_packets: total_pkts,
                max_total_materialized_bytes: total_bytes,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&doc10)
            .unwrap()
            .frames
            .len(),
            10
        );
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_packets: total_pkts - 1,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&doc10),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_packets",
                requested: full10.materialized_packets,
                limit: full10.materialized_packets - 1,
                frame_ordinal: 10,
            })
        );
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_materialized_bytes: total_bytes - 1,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&doc10),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: full10.materialized_bytes,
                limit: full10.materialized_bytes - 1,
                frame_ordinal: 10,
            })
        );

        // 4. Corrupt suffix after frame 1 still fails closed during decode_trace before prefix replay.
        let mut wire10 =
            encode_trace(&doc10, VrTraceCodec::Lz4Chunks, &VrTraceLimits::default()).unwrap();
        let last = wire10.last_mut().unwrap();
        *last ^= 0xFF;
        assert!(decode_trace(&wire10, &VrTraceLimits::default()).is_err());
    }

    #[test]
    fn c9_packet_extra_bytes_accounts_upload_and_boxed_variants() {
        use crate::pipeline::{ColorSpace, DepthConvention, PresentPacket, TemporalUpscaleInputs};

        let dummy_img = viberden_types::ImageHandle::from_raw_parts(0, 1).unwrap();
        let dummy_buf = viberden_types::BufferHandle::from_raw_parts(0, 1).unwrap();
        assert_eq!(
            super::packet_extra_bytes(&RenderPacket::UploadBuffer {
                buffer: dummy_buf,
                offset_bytes: 0,
                data: vec![0_u8; 96].into_boxed_slice(),
            }),
            96
        );
        assert_eq!(
            super::packet_extra_bytes(&RenderPacket::Present(Box::new(PresentPacket {
                frame_id: FrameId::new(1),
                target: dummy_img,
                has_temporal_inputs: false,
                reset: false,
                guest_rect: SurfaceRect {
                    x: 0,
                    y: 0,
                    width: 8,
                    height: 8,
                },
                transform: PresentTransform::Identity,
                swapchain_width: 8,
                swapchain_height: 8,
                swapchain_format: PixelFormat::Rgba8Unorm,
                filter: PresentFilterMode::Bilinear,
            }))),
            u64::try_from(size_of::<PresentPacket>()).unwrap()
        );
        assert_eq!(
            super::packet_extra_bytes(&RenderPacket::TemporalUpscale(Box::new(
                TemporalUpscaleInputs {
                    color: dummy_img,
                    depth: dummy_img,
                    motion_vectors: dummy_img,
                    output: dummy_img,
                    reactive_mask: None,
                    exposure: None,
                    render_width: 8,
                    render_height: 8,
                    upscale_width: 8,
                    upscale_height: 8,
                    jitter: [0.0, 0.0],
                    motion_vector_scale: [1.0, 1.0],
                    depth_convention: DepthConvention::ZeroToOne,
                    color_space: ColorSpace::LdrTonemapped,
                    reset: false,
                    frame_time_ms: 16.0,
                    camera: None,
                }
            ))),
            u64::try_from(size_of::<TemporalUpscaleInputs>()).unwrap()
        );
        assert_eq!(super::packet_extra_bytes(&RenderPacket::EndRenderPass), 0);
    }

    #[test]
    fn c9_large_upload_pre_read_guard_and_exact_limit_upload_reuse_behave_strictly() {
        let mut w = VrTraceWriter::new(sample_meta(8, 8), VrTraceLimits::default()).unwrap();
        let (s, c) = (sp(0), ch(0));
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: s,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        map_pages(&mut w, s, &[(0x10_0000, 0x1000), (0x20_0000, 0x1_0000)]);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: c,
            address_space: s,
        })
        .unwrap();
        let mut big_vb = Vec::new();
        for _ in 0..20 {
            big_vb.extend_from_slice(&sample_quad_bytes(0.5));
        }
        assert_eq!(big_vb.len(), 60 * 24);
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &big_vb)
            .unwrap();
        w.end_snapshot().unwrap();

        let mut words = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        words.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 60));
        words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 60));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: c,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: words,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![default_layer(s, GpuVAddr::new(0x20_0000), 8, 8)],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let doc = w.finish().unwrap();

        let base = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc)
            .unwrap();
        // Exact limit succeeds even though draw 2 shares the 1440-byte VB via ActiveUploadProof!
        let exact_bytes = usize::try_from(base.materialized_bytes).unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_materialized_bytes: exact_bytes,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&doc)
            .unwrap()
            .materialized_bytes,
            base.materialized_bytes
        );
        // Tight byte limit below the 1440-byte upload fails closed before reading VB bytes from RAM.
        let pkt_sz = size_of::<RenderPacket>();
        let small_limit = pkt_sz * 2 + 512;
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_materialized_bytes: small_limit,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document(&doc),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: u64::try_from(pkt_sz * 2 + big_vb.len()).unwrap(),
                limit: u64::try_from(small_limit).unwrap(),
                frame_ordinal: 1,
            })
        );
    }
}
