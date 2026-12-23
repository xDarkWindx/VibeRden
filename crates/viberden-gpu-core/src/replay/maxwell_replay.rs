//! Pure Layer 1 live `.vrtrace` recorder and Maxwell GPFIFO trace replay (`docs/architecture.md` §9).
//!
//! Bridges real guest `nvdrv` GPFIFO submits, GMMU mappings, guest physical memory deltas, and VI
//! `Present` frame boundaries into validated `.vrtrace` v1 documents, and replays those documents
//! deterministically through [`MaxwellChannelExecutor`] + [`Maxwell3dDrawSink`] with `--record-from`
//! round-trip support.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;

use viberden_memory_model::{DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MappingEpochClock};
use viberden_types::{
    AddressSpaceDomain, AddressSpaceHandle, ByteLen, ChannelDomain, ChannelHandle, FrameId,
    GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr, SlotMap, SpanSegment, WorkSeq,
};

use super::ram::{GuestSparseRam, MaterializationBudget, resolve_mapped_backing, to_u64};
use super::{RecordFromConfig, ReplayLimits};
use crate::maxwell::{
    AcquireWaiters, BlockLinearSubrect, BlockLinearSurfaceDesc, GpuExecError, GpuMemoryBus,
    GpuMemoryReader, Maxwell3dDrawSink, MaxwellChannelExecutor, ParkedAcquire, unswizzle_subrect,
};
use crate::pipeline::PipelineError as E;
use crate::synthetic::SYNTHETIC_ENGINE_CLASS;
use crate::vrtrace::{
    AddressSpaceKind, PixelFormat, PresentLayer, PresentTransform, SurfaceBacking,
    SurfaceMemoryLayout, SyncpointState, VrTraceDocument, VrTraceLimits, VrTraceMetadata,
    VrTraceRecord, VrTraceWriter, Xxh3Hash128,
};

const PRIMARY_SPACE_BITS: u32 = 40;
const MAX_PRESENT_DECODE_BYTES: u64 = 67_108_864;
const GOB_WIDTH_BYTES: u32 = 64;
const GOB_HEIGHT_ROWS: u32 = 8;

/// Returns `true` if `doc` should be replayed through [`MaxwellTraceReplaySession`] rather than
/// the Phase 0 synthetic clear-quad [`super::TraceReplaySession`].
#[must_use]
pub fn is_maxwell_gpfifo_trace(doc: &VrTraceDocument) -> bool {
    let has_gpfifo = doc.stream_records().iter().any(|rec| {
        matches!(
            rec,
            VrTraceRecord::GpuSubmit { gpfifo_entries, .. } if !gpfifo_entries.is_empty()
        )
    });
    if has_gpfifo {
        return true;
    }
    let has_synthetic = doc.snapshot_records().iter().any(|rec| {
        matches!(
            rec,
            VrTraceRecord::EngineState(st) if st.engine_class == SYNTHETIC_ENGINE_CLASS
        )
    }) || doc.stream_records().iter().any(|rec| {
        matches!(
            rec,
            VrTraceRecord::GpuSubmit { inline_words, .. } if !inline_words.is_empty()
        )
    });
    !has_synthetic
        && doc
            .stream_records()
            .iter()
            .any(|rec| matches!(rec, VrTraceRecord::Present { .. }))
}

/// Primary 40-bit GMMU address-space handle emitted by [`LiveTraceRecorder`].
#[must_use]
pub fn live_primary_address_space() -> Option<AddressSpaceHandle> {
    AddressSpaceHandle::from_raw_parts(0, 1)
}

#[derive(Debug, Clone)]
enum StreamEvent {
    GmmuUnmap {
        gpu_va: GpuVAddr,
        len: ByteLen,
    },
    GmmuMap {
        gpu_va: GpuVAddr,
        paddr: GuestPAddr,
        len: ByteLen,
    },
    CpuWrite {
        paddr: GuestPAddr,
        bytes: Vec<u8>,
    },
    GpuSubmit {
        channel: ChannelHandle,
        gpfifo_entries: Vec<u64>,
    },
    Present {
        layer: PresentLayer,
    },
}

/// Pure Layer 1 live `.vrtrace` v1 recorder for `viberden-cli run --record-trace`.
///
/// Tracks shadow physical memory pages, active 4 KiB GMMU mappings, channels, syncpoints, and
/// presented frame boundaries; opens a clean snapshot at `from_frame` (1-based) and assembles a
/// validated [`VrTraceDocument`] on [`Self::finish`].
#[derive(Debug)]
pub struct LiveTraceRecorder {
    metadata: VrTraceMetadata,
    limits: VrTraceLimits,
    from_frame: NonZeroU64,
    primary_space: AddressSpaceHandle,
    shadow_ram: BTreeMap<u64, Vec<u8>>,
    active_mappings: BTreeMap<u64, GuestPAddr>,
    syncpoints: BTreeMap<u32, u64>,
    frames_seen: u64,
    recording_started: bool,
    snapshot_mappings: BTreeMap<u64, GuestPAddr>,
    snapshot_ram: BTreeMap<u64, Vec<u8>>,
    snapshot_syncpoints: BTreeMap<u32, u64>,
    recorded_channels: BTreeSet<ChannelHandle>,
    events: Vec<StreamEvent>,
    recorded_frames: u64,
    first_present_dims: Option<(u32, u32)>,
    trace_capture_drops: u64,
}

impl LiveTraceRecorder {
    /// Creates a new live recorder after validating `metadata` and `limits`.
    pub fn new(
        metadata: VrTraceMetadata,
        limits: VrTraceLimits,
        from_frame: NonZeroU64,
    ) -> Result<Self, E> {
        limits.validate()?;
        metadata.validate()?;
        let primary_space = live_primary_address_space().ok_or(E::ResourceError(
            "failed to construct primary address space",
        ))?;
        Ok(Self {
            metadata,
            limits,
            from_frame,
            primary_space,
            shadow_ram: BTreeMap::new(),
            active_mappings: BTreeMap::new(),
            syncpoints: BTreeMap::new(),
            frames_seen: 0,
            recording_started: false,
            snapshot_mappings: BTreeMap::new(),
            snapshot_ram: BTreeMap::new(),
            snapshot_syncpoints: BTreeMap::new(),
            recorded_channels: BTreeSet::new(),
            events: Vec::new(),
            recorded_frames: 0,
            first_present_dims: None,
            trace_capture_drops: 0,
        })
    }

    /// Returns the primary [`AddressSpaceHandle`] used by this recorder.
    #[must_use]
    pub const fn primary_space(&self) -> AddressSpaceHandle {
        self.primary_space
    }

    /// Returns the number of `Present` frames recorded so far (at or after `from_frame`).
    #[must_use]
    pub const fn recorded_frames(&self) -> u64 {
        self.recorded_frames
    }

    /// Returns the number of dropped trace-capture events (e.g., overflowing or misaligned GPU
    /// mappings) observed since this recorder was created.
    #[must_use]
    pub const fn trace_capture_drops(&self) -> u64 {
        self.trace_capture_drops
    }

    /// Records a dropped trace-capture event so [`Self::finish`] fails closed instead of silently
    /// producing an incomplete `.vrtrace`.
    pub const fn record_capture_drop(&mut self) {
        self.trace_capture_drops = self.trace_capture_drops.saturating_add(1);
    }

    fn ensure_started(&mut self) {
        if !self.recording_started && self.frames_seen >= self.from_frame.get().saturating_sub(1) {
            self.snapshot_mappings = self.active_mappings.clone();
            self.snapshot_ram = self.shadow_ram.clone();
            self.snapshot_syncpoints = self.syncpoints.clone();
            self.recording_started = true;
        }
    }

    /// Synchronizes a 4 KiB-aligned GPU VA -> physical mapping range into the live trace.
    pub fn sync_gpu_mapping(&mut self, gpu_va: GpuVAddr, paddr: GuestPAddr, len: ByteLen) {
        if len.is_zero() {
            return;
        }
        let page = GUEST_PAGE_SIZE;
        let va_start = gpu_va.get().saturating_sub(gpu_va.get() % page);
        let Some(va_end_raw) = gpu_va.get().checked_add(len.get()) else {
            self.record_capture_drop();
            return;
        };
        let page_offset_in_first = gpu_va.get().saturating_sub(va_start);
        let Some(pa_start) = paddr.get().checked_sub(page_offset_in_first) else {
            self.record_capture_drop();
            return;
        };
        if !GuestPAddr::new(pa_start).is_aligned(page) {
            self.record_capture_drop();
            return;
        }
        self.ensure_started();
        let page_count = va_end_raw.saturating_sub(va_start).div_ceil(page);
        for idx in 0..page_count {
            let off = idx.saturating_mul(page);
            let gpu_page = va_start.saturating_add(off);
            let phys_page = GuestPAddr::new(pa_start.saturating_add(off));
            let prev = self.active_mappings.insert(gpu_page, phys_page);
            if self.recording_started && prev != Some(phys_page) {
                if prev.is_some() {
                    self.events.push(StreamEvent::GmmuUnmap {
                        gpu_va: GpuVAddr::new(gpu_page),
                        len: ByteLen::new(page),
                    });
                }
                self.events.push(StreamEvent::GmmuMap {
                    gpu_va: GpuVAddr::new(gpu_page),
                    paddr: phys_page,
                    len: ByteLen::new(page),
                });
            }
        }
    }

    /// Synchronizes guest physical bytes written by CPU/HLE into shadow RAM, emitting `CpuWrite`
    /// only when the bytes differ from the last recorded state.
    pub fn sync_cpu_bytes(&mut self, paddr: GuestPAddr, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.ensure_started();
        let page_size = usize::try_from(GUEST_PAGE_SIZE).unwrap_or(4096);
        let mut cursor_pa = paddr.get();
        let mut rest = bytes;
        while !rest.is_empty() {
            let in_page = usize::try_from(cursor_pa % GUEST_PAGE_SIZE).unwrap_or(0);
            let page_base = cursor_pa.saturating_sub(to_u64(in_page));
            let take = rest.len().min(page_size.saturating_sub(in_page));
            if take == 0 {
                break;
            }
            let Some((chunk, tail)) = rest.split_at_checked(take) else {
                break;
            };
            let changed = match self.shadow_ram.get_mut(&page_base) {
                Some(existing) => {
                    let slice = existing.get_mut(in_page..in_page.saturating_add(take));
                    if let Some(dst) = slice
                        && dst != chunk
                    {
                        dst.copy_from_slice(chunk);
                        true
                    } else {
                        false
                    }
                }
                None => {
                    if chunk.iter().all(|&b| b == 0) {
                        false
                    } else {
                        let mut page = vec![0_u8; page_size];
                        if let Some(dst) = page.get_mut(in_page..in_page.saturating_add(take)) {
                            dst.copy_from_slice(chunk);
                        }
                        self.shadow_ram.insert(page_base, page);
                        true
                    }
                }
            };
            if changed && self.recording_started {
                self.events.push(StreamEvent::CpuWrite {
                    paddr: GuestPAddr::new(cursor_pa),
                    bytes: chunk.to_vec(),
                });
            }
            cursor_pa = cursor_pa.saturating_add(to_u64(take));
            rest = tail;
        }
    }

    /// Updates shadow RAM for bytes written by the GPU itself (without emitting `CpuWrite`),
    /// since replay reproduces GPU writes when executing `GpuSubmit`.
    pub fn record_gpu_write(&mut self, paddr: GuestPAddr, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let page_size = usize::try_from(GUEST_PAGE_SIZE).unwrap_or(4096);
        let mut cursor_pa = paddr.get();
        let mut rest = bytes;
        while !rest.is_empty() {
            let in_page = usize::try_from(cursor_pa % GUEST_PAGE_SIZE).unwrap_or(0);
            let page_base = cursor_pa.saturating_sub(to_u64(in_page));
            let take = rest.len().min(page_size.saturating_sub(in_page));
            if take == 0 {
                break;
            }
            let Some((chunk, tail)) = rest.split_at_checked(take) else {
                break;
            };
            let page = self
                .shadow_ram
                .entry(page_base)
                .or_insert_with(|| vec![0_u8; page_size]);
            if let Some(dst) = page.get_mut(in_page..in_page.saturating_add(take)) {
                dst.copy_from_slice(chunk);
            }
            cursor_pa = cursor_pa.saturating_add(to_u64(take));
            rest = tail;
        }
    }

    /// Records a Host1x syncpoint update (included in the snapshot if seen before `from_frame`).
    pub fn record_syncpoint(&mut self, id: u32, value: u64) {
        self.syncpoints.insert(id, value);
    }

    /// Records a guest `nvdrv` GPFIFO submission on `channel`.
    pub fn record_gpu_submit(&mut self, channel: ChannelHandle, gpfifo_entries: &[u64]) {
        if gpfifo_entries.is_empty() {
            return;
        }
        self.ensure_started();
        if self.recording_started {
            self.recorded_channels.insert(channel);
            self.events.push(StreamEvent::GpuSubmit {
                channel,
                gpfifo_entries: gpfifo_entries.to_vec(),
            });
        }
    }

    /// Records a VI `Present` frame boundary.
    pub fn record_present(&mut self, layer: PresentLayer) {
        self.ensure_started();
        if self.recording_started {
            if self.first_present_dims.is_none() {
                self.first_present_dims = Some((layer.width, layer.height));
            }
            self.events.push(StreamEvent::Present { layer });
            self.recorded_frames = self.recorded_frames.saturating_add(1);
        }
        self.frames_seen = self.frames_seen.saturating_add(1);
    }

    /// Finalizes and validates the captured `.vrtrace` v1 document.
    ///
    /// Fails closed if any capture event was dropped (`trace_capture_drops > 0`) or with
    /// [`E::RecordFromOutOfRange`] if fewer than `from_frame` frames were presented during the
    /// run.
    pub fn finish(mut self) -> Result<VrTraceDocument, E> {
        use VrTraceRecord as R;
        if self.trace_capture_drops > 0 {
            return Err(E::ResourceError(
                "live trace capture dropped mapping or memory event",
            ));
        }
        if self.frames_seen < self.from_frame.get() {
            return Err(E::RecordFromOutOfRange(
                self.from_frame.get(),
                self.frames_seen,
            ));
        }
        if let Some((w, h)) = self.first_present_dims {
            self.metadata.surface_width = w;
            self.metadata.surface_height = h;
        }
        let mut writer = VrTraceWriter::new(self.metadata, self.limits)?;
        writer.push_record(R::AddressSpaceCreate {
            space: self.primary_space,
            kind: AddressSpaceKind::Gmmu,
            address_bits: PRIMARY_SPACE_BITS,
        })?;
        for (gpu_va, paddr) in self.snapshot_mappings {
            writer.push_record(R::GmmuMap {
                space: self.primary_space,
                gpu_va: GpuVAddr::new(gpu_va),
                paddr,
                len: ByteLen::new(GUEST_PAGE_SIZE),
            })?;
        }
        for channel in self.recorded_channels {
            writer.push_record(R::ChannelCreate {
                channel,
                address_space: self.primary_space,
            })?;
        }
        if !self.snapshot_syncpoints.is_empty() {
            let syncpoints = self
                .snapshot_syncpoints
                .into_iter()
                .map(|(id, value)| SyncpointState { id, value })
                .collect();
            writer.push_record(R::SyncpointSnapshot { syncpoints })?;
        }
        for (page_base, bytes) in self.snapshot_ram {
            writer.push_snapshot_memory(GuestPAddr::new(page_base), &bytes)?;
        }
        writer.push_record(R::SnapshotEnd)?;

        let mut next_work_seq = 1_u64;
        let mut next_frame_id = 1_u64;
        for ev in self.events {
            match ev {
                StreamEvent::GmmuUnmap { gpu_va, len } => {
                    writer.push_record(R::GmmuUnmap {
                        space: self.primary_space,
                        gpu_va,
                        len,
                    })?;
                }
                StreamEvent::GmmuMap { gpu_va, paddr, len } => {
                    writer.push_record(R::GmmuMap {
                        space: self.primary_space,
                        gpu_va,
                        paddr,
                        len,
                    })?;
                }
                StreamEvent::CpuWrite { paddr, bytes } => {
                    writer.push_record(R::CpuWrite {
                        paddr,
                        work_seq: WorkSeq::new(next_work_seq),
                        bytes,
                    })?;
                }
                StreamEvent::GpuSubmit {
                    channel,
                    gpfifo_entries,
                } => {
                    writer.push_record(R::GpuSubmit {
                        channel,
                        work_seq: WorkSeq::new(next_work_seq),
                        gpfifo_entries,
                        inline_words: Vec::new(),
                    })?;
                    next_work_seq = next_work_seq.saturating_add(1);
                }
                StreamEvent::Present { layer } => {
                    writer.push_record(R::Present {
                        frame_id: FrameId::new(next_frame_id),
                        layers: vec![layer],
                        fences: Vec::new(),
                    })?;
                    next_frame_id = next_frame_id.saturating_add(1);
                }
            }
        }
        writer.push_record(R::End)?;
        Ok(writer.finish()?)
    }
}

/// Deterministic presented frame output produced by [`MaxwellTraceReplaySession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxwellReplayFrame {
    pub frame_id: FrameId,
    pub width: u32,
    pub height: u32,
    pub pixel_hash: Xxh3Hash128,
}

/// Outcome of replaying a Maxwell GPFIFO `.vrtrace` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaxwellReplayOutcome {
    pub frames: Vec<MaxwellReplayFrame>,
    /// Submits that ran to their end.
    pub submits_ok: u64,
    /// Channels left at a semaphore that nothing in the replayed part of the trace released.
    pub parked: Vec<(ChannelHandle, ParkedAcquire)>,
    pub recorded_trace: Option<VrTraceDocument>,
}

struct ReplayGpuBus<'a> {
    space: &'a GmmuAddressSpace,
    ram: &'a mut GuestSparseRam,
    syncpoints: &'a mut BTreeMap<u32, u64>,
    gpu_time_ns: u64,
}

impl GpuMemoryReader for ReplayGpuBus<'_> {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        if dst.is_empty() {
            return Ok(());
        }
        let len = ByteLen::new(to_u64(dst.len()));
        let segs = resolve_mapped_backing(self.space, "maxwell_replay_read", gpu_va, len)
            .map_err(|_| GpuExecError::UnmappedGpuVa { gpu_va, len })?;
        let bytes = self
            .ram
            .read_backing_segments(&segs, len)
            .map_err(|_| GpuExecError::UnmappedGpuVa { gpu_va, len })?;
        dst.copy_from_slice(&bytes);
        Ok(())
    }
}

impl GpuMemoryBus for ReplayGpuBus<'_> {
    fn dma_segment(&self, va: GpuVAddr, len: usize) -> Option<(usize, bool)> {
        let seg = self
            .space
            .translate_span(va, ByteLen::new(to_u64(len)))
            .ok()?
            .next()?;
        Some((
            usize::try_from(seg.len().get()).ok()?,
            matches!(seg, viberden_types::SpanSegment::Mapped { .. }),
        ))
    }

    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        if src.is_empty() {
            return Ok(());
        }
        let len = ByteLen::new(to_u64(src.len()));
        let segs = resolve_mapped_backing(self.space, "maxwell_replay_write", gpu_va, len)
            .map_err(|_| GpuExecError::UnmappedGpuVa { gpu_va, len })?;
        let mut off = 0_usize;
        for (paddr, seg_len) in segs {
            let take = usize::try_from(seg_len.get()).unwrap_or(0);
            let Some(chunk) = src.get(off..off.saturating_add(take)) else {
                return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
            };
            self.ram
                .write(paddr, chunk)
                .map_err(|_| GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            off = off.saturating_add(take);
        }
        Ok(())
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        let entry = self.syncpoints.entry(id).or_insert(0);
        *entry = entry.saturating_add(1);
        Ok(())
    }

    fn timestamp_ns(&self) -> u64 {
        self.gpu_time_ns
    }

    fn resolve_backing_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        out.clear();
        let blen = ByteLen::new(len);
        let segs = resolve_mapped_backing(self.space, "maxwell_replay_phys", gpu_va, blen)
            .map_err(|_| GpuExecError::UnmappedGpuVa { gpu_va, len: blen })?;
        for (paddr, seg_len) in segs {
            out.push((paddr.get(), seg_len.get()));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct MaxwellChannelSlot {
    local_space: AddressSpaceHandle,
    executor: MaxwellChannelExecutor,
}

struct MaxwellSubRecorder {
    writer: VrTraceWriter,
    next_work_seq: u64,
    next_frame_id: u64,
}

impl MaxwellSubRecorder {
    fn open(
        orig_meta: &VrTraceMetadata,
        cfg: &RecordFromConfig,
        sess: &mut MaxwellTraceReplaySession,
        frame_ordinal: u64,
    ) -> Result<Self, E> {
        use VrTraceRecord as R;
        if !sess.parked().is_empty() {
            return Err(E::ResourceError(
                "a channel waits at a semaphore where the recording starts",
            ));
        }
        let meta = VrTraceMetadata {
            producer_build: cfg.producer_build.clone(),
            ..orig_meta.clone()
        };
        let mut writer = VrTraceWriter::new(meta, VrTraceLimits::default())?;
        for &space in &sess.space_order {
            let gmmu = sess.gmmu(space)?;
            writer.push_record(R::AddressSpaceCreate {
                space,
                kind: AddressSpaceKind::Gmmu,
                address_bits: gmmu.address_bits(),
            })?;
            let iter = gmmu
                .translate_span(GpuVAddr::ZERO, ByteLen::new(gmmu.address_limit()))
                .map_err(|_| E::ResourceError("maxwell snapshot translate_span failed"))?;
            let mut cursor = 0_u64;
            for seg in iter {
                let len = seg.len();
                if let SpanSegment::Mapped { paddr, .. } = seg {
                    writer.push_record(R::GmmuMap {
                        space,
                        gpu_va: GpuVAddr::new(cursor),
                        paddr,
                        len,
                    })?;
                }
                cursor = cursor.saturating_add(len.get());
            }
        }
        for &channel in &sess.channel_order {
            let slot = sess
                .channels
                .get(channel)
                .map_err(|_| E::ResourceError("unknown channel"))?;
            writer.push_record(R::ChannelCreate {
                channel,
                address_space: slot.local_space,
            })?;
        }
        if !sess.syncpoints.is_empty() {
            let syncpoints = sess
                .syncpoints
                .iter()
                .map(|(&id, &value)| SyncpointState { id, value })
                .collect();
            writer.push_record(R::SyncpointSnapshot { syncpoints })?;
        }
        sess.ram
            .export_to_writer(&mut writer, &mut sess.budget, frame_ordinal)?;
        writer.push_record(R::SnapshotEnd)?;
        Ok(Self {
            writer,
            next_work_seq: 1,
            next_frame_id: 1,
        })
    }

    fn forward(&mut self, rec: &VrTraceRecord, sess: &MaxwellTraceReplaySession) -> Result<(), E> {
        use VrTraceRecord as R;
        let mapped = match rec {
            R::GmmuMap {
                space,
                gpu_va,
                paddr,
                len,
            } => R::GmmuMap {
                space: sess.local_space(*space)?,
                gpu_va: *gpu_va,
                paddr: *paddr,
                len: *len,
            },
            R::GmmuUnmap { space, gpu_va, len } => R::GmmuUnmap {
                space: sess.local_space(*space)?,
                gpu_va: *gpu_va,
                len: *len,
            },
            R::CpuWrite { paddr, bytes, .. } => R::CpuWrite {
                paddr: *paddr,
                work_seq: WorkSeq::new(self.next_work_seq),
                bytes: bytes.clone(),
            },
            R::GpuSubmit {
                channel,
                gpfifo_entries,
                inline_words,
                ..
            } => {
                let ws = WorkSeq::new(self.next_work_seq);
                self.next_work_seq = self.next_work_seq.saturating_add(1);
                R::GpuSubmit {
                    channel: sess.local_channel(*channel)?,
                    work_seq: ws,
                    gpfifo_entries: gpfifo_entries.clone(),
                    inline_words: inline_words.clone(),
                }
            }
            R::Present { layers, fences, .. } => {
                let fid = FrameId::new(self.next_frame_id);
                self.next_frame_id = self.next_frame_id.saturating_add(1);
                let mut out_layers = Vec::with_capacity(layers.len());
                for layer in layers {
                    let mut l = *layer;
                    if let SurfaceBacking::GpuVirtual {
                        address_space,
                        gpu_va,
                    } = l.backing
                    {
                        l.backing = SurfaceBacking::GpuVirtual {
                            address_space: sess.local_space(address_space)?,
                            gpu_va,
                        };
                    }
                    out_layers.push(l);
                }
                R::Present {
                    frame_id: fid,
                    layers: out_layers,
                    fences: fences.clone(),
                }
            }
            _ => return Ok(()),
        };
        self.writer.push_record(mapped)?;
        Ok(())
    }

    fn finish(mut self) -> Result<VrTraceDocument, E> {
        self.writer.push_record(VrTraceRecord::End)?;
        Ok(self.writer.finish()?)
    }
}

/// Pure Layer 1 deterministic replay session for Maxwell GPFIFO `.vrtrace` captures.
#[derive(Debug)]
pub struct MaxwellTraceReplaySession {
    limits: ReplayLimits,
    budget: MaterializationBudget,
    clock: MappingEpochClock,
    ram: GuestSparseRam,
    spaces: SlotMap<AddressSpaceDomain, Option<GmmuAddressSpace>>,
    channels: SlotMap<ChannelDomain, MaxwellChannelSlot>,
    space_map: BTreeMap<AddressSpaceHandle, AddressSpaceHandle>,
    space_order: Vec<AddressSpaceHandle>,
    channel_map: BTreeMap<ChannelHandle, ChannelHandle>,
    channel_order: Vec<ChannelHandle>,
    syncpoints: BTreeMap<u32, u64>,
    frames: Vec<MaxwellReplayFrame>,
    submits_ok: u64,
    gpu_time_ns: u64,
    acquire_waiters: AcquireWaiters,
}

impl MaxwellTraceReplaySession {
    /// Creates a clean Maxwell trace replay session after validating `limits`.
    pub fn new(limits: ReplayLimits) -> Result<Self, E> {
        limits.validate()?;
        let spaces = SlotMap::with_max_slots(limits.max_address_spaces)
            .ok_or(E::ResourceError("zero slot map limit"))?;
        let channels = SlotMap::with_max_slots(limits.max_channels)
            .ok_or(E::ResourceError("zero slot map limit"))?;
        Ok(Self {
            limits,
            budget: MaterializationBudget::new(
                limits.max_total_packets,
                limits.max_total_materialized_bytes,
            ),
            clock: MappingEpochClock::new(),
            ram: GuestSparseRam::new(limits.max_guest_ram_bytes),
            spaces,
            channels,
            space_map: BTreeMap::new(),
            space_order: Vec::new(),
            channel_map: BTreeMap::new(),
            channel_order: Vec::new(),
            syncpoints: BTreeMap::new(),
            frames: Vec::new(),
            submits_ok: 0,
            gpu_time_ns: 0,
            acquire_waiters: AcquireWaiters::default(),
        })
    }

    /// Replays `doc` using `sink_3d`, optionally stopping after `max_frames` or re-recording from
    /// `record_from`.
    pub fn replay_document(
        mut self,
        doc: &VrTraceDocument,
        sink_3d: &mut dyn Maxwell3dDrawSink,
        record_from: Option<&RecordFromConfig>,
        max_frames: Option<NonZeroU64>,
    ) -> Result<MaxwellReplayOutcome, E> {
        if let Some(limit) = max_frames {
            let total_presents = to_u64(
                doc.stream_records()
                    .iter()
                    .filter(|r| matches!(r, VrTraceRecord::Present { .. }))
                    .count(),
            );
            if limit.get() > total_presents {
                return Err(E::FrameLimitExceedsTrace(limit.get(), total_presents));
            }
        }
        let mut blobs: BTreeMap<Xxh3Hash128, &[u8]> = BTreeMap::new();
        for rec in doc.snapshot_records() {
            self.apply_record(rec, &mut blobs, sink_3d)?;
        }
        let mut sub_rec: Option<MaxwellSubRecorder> = None;
        for rec in doc.stream_records() {
            if matches!(rec, VrTraceRecord::End) {
                break;
            }
            let replayed = to_u64(self.frames.len());
            if let Some(cfg) = record_from
                && sub_rec.is_none()
                && replayed == cfg.from_frame.get().saturating_sub(1)
            {
                sub_rec = Some(MaxwellSubRecorder::open(
                    doc.metadata(),
                    cfg,
                    &mut self,
                    replayed.saturating_add(1),
                )?);
            }
            self.apply_record(rec, &mut blobs, sink_3d)?;
            if let Some(active) = sub_rec.as_mut() {
                active.forward(rec, &self)?;
            }
            if let Some(limit) = max_frames
                && to_u64(self.frames.len()) >= limit.get()
            {
                break;
            }
        }
        let recorded_trace = if let Some(cfg) = record_from {
            let replayed = to_u64(self.frames.len());
            if cfg.from_frame.get() > replayed {
                return Err(E::RecordFromOutOfRange(cfg.from_frame.get(), replayed));
            }
            let active = sub_rec.ok_or(E::ResourceError("missing active trace recorder"))?;
            Some(active.finish()?)
        } else {
            None
        };
        Ok(MaxwellReplayOutcome {
            parked: self.parked(),
            frames: self.frames,
            submits_ok: self.submits_ok,
            recorded_trace,
        })
    }

    fn parked(&self) -> Vec<(ChannelHandle, ParkedAcquire)> {
        self.channel_order
            .iter()
            .filter_map(|&channel| {
                let slot = self.channels.get(channel).ok()?;
                Some((channel, slot.executor.parked_acquire()?))
            })
            .collect()
    }

    /// Goes on with the channels that wait at a semaphore, until none of them gets any further.
    fn run_parked(&mut self, sink_3d: &mut dyn Maxwell3dDrawSink) -> Result<(), E> {
        let mut moved = true;
        while std::mem::take(&mut moved) {
            for &channel in &self.channel_order {
                let slot = self
                    .channels
                    .get_mut(channel)
                    .map_err(|_| E::ResourceError("unknown channel"))?;
                if !slot.executor.is_parked() {
                    continue;
                }
                let space = self
                    .spaces
                    .get(slot.local_space)
                    .ok()
                    .and_then(Option::as_ref)
                    .ok_or(E::ResourceError("unknown address_space"))?;
                let mut bus = ReplayGpuBus {
                    space,
                    ram: &mut self.ram,
                    syncpoints: &mut self.syncpoints,
                    gpu_time_ns: self.gpu_time_ns,
                };
                let (stats, completed) = slot
                    .executor
                    .resume_with_3d_sink(&mut bus, sink_3d)
                    .map_err(|_| E::ResourceError("maxwell gpfifo replay resume failed"))?;
                self.submits_ok = self.submits_ok.saturating_add(to_u64(completed));
                moved |= stats.semaphore_acquires > stats.acquire_suspensions;
            }
        }
        Ok(())
    }

    fn local_space(&self, h: AddressSpaceHandle) -> Result<AddressSpaceHandle, E> {
        self.space_map
            .get(&h)
            .copied()
            .ok_or(E::ResourceError("unknown address_space"))
    }

    fn local_channel(&self, h: ChannelHandle) -> Result<ChannelHandle, E> {
        self.channel_map
            .get(&h)
            .copied()
            .ok_or(E::ResourceError("unknown channel"))
    }

    fn gmmu(&self, h: AddressSpaceHandle) -> Result<&GmmuAddressSpace, E> {
        self.spaces
            .get(h)
            .ok()
            .and_then(Option::as_ref)
            .ok_or(E::ResourceError("unknown address_space"))
    }

    fn gmmu_mut(&mut self, h: AddressSpaceHandle) -> Result<&mut GmmuAddressSpace, E> {
        self.spaces
            .get_mut(h)
            .ok()
            .and_then(Option::as_mut)
            .ok_or(E::ResourceError("unknown address_space"))
    }

    fn apply_record<'a>(
        &mut self,
        rec: &'a VrTraceRecord,
        blobs: &mut BTreeMap<Xxh3Hash128, &'a [u8]>,
        sink_3d: &mut dyn Maxwell3dDrawSink,
    ) -> Result<(), E> {
        use VrTraceRecord as R;
        match rec {
            R::AddressSpaceCreate {
                space,
                kind,
                address_bits,
            } => {
                if *kind != AddressSpaceKind::Gmmu {
                    return Err(E::UnsupportedRecord("AddressSpaceCreate(Smmu)"));
                }
                let local = self.spaces.insert(None).map_err(|_| {
                    let lim = u64::from(self.limits.max_address_spaces);
                    E::ReplayLimitExceeded("max_address_spaces", lim.saturating_add(1), lim)
                })?;
                let gmmu = GmmuAddressSpace::with_config(
                    local,
                    self.clock.clone(),
                    *address_bits,
                    DEFAULT_MAX_MAPPINGS,
                )
                .map_err(|_| E::ResourceError("invalid gmmu address_bits"))?;
                if let Ok(slot) = self.spaces.get_mut(local) {
                    *slot = Some(gmmu);
                }
                self.space_map.insert(*space, local);
                self.space_order.push(local);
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
                let mut executor = MaxwellChannelExecutor::with_defaults(*channel)
                    .map_err(|_| E::ResourceError("failed to create MaxwellChannelExecutor"))?;
                executor.set_acquire_waiters(
                    self.acquire_waiters
                        .in_space(u64::from(local_space.index())),
                );
                let local_ch = self
                    .channels
                    .insert(MaxwellChannelSlot {
                        local_space,
                        executor,
                    })
                    .map_err(|_| {
                        let lim = u64::from(self.limits.max_channels);
                        E::ReplayLimitExceeded("max_channels", lim.saturating_add(1), lim)
                    })?;
                self.channel_map.insert(*channel, local_ch);
                self.channel_order.push(local_ch);
            }
            R::MemoryBlob { hash, data } => {
                blobs.insert(*hash, data.as_slice());
            }
            R::MemoryRangeRef {
                paddr,
                len,
                blob_hash,
                blob_offset,
            } => {
                let data = blobs
                    .get(blob_hash)
                    .ok_or(E::ResourceError("missing snapshot memory blob"))?;
                let start = usize::try_from(*blob_offset).unwrap_or(usize::MAX);
                let count = usize::try_from(len.get()).unwrap_or(usize::MAX);
                let end = start
                    .checked_add(count)
                    .ok_or(E::ResourceError("blob oob"))?;
                let slice = data
                    .get(start..end)
                    .ok_or(E::ResourceError("blob slice out of range"))?;
                self.ram.write(*paddr, slice)?;
            }
            R::SnapshotEnd => blobs.clear(),
            R::SyncpointSnapshot { syncpoints } => {
                for sp in syncpoints {
                    self.syncpoints.insert(sp.id, sp.value);
                }
            }
            R::CpuWrite { paddr, bytes, .. } => {
                self.ram.write(*paddr, bytes)?;
                self.run_parked(sink_3d)?;
            }
            R::GpuSubmit {
                channel,
                work_seq,
                gpfifo_entries,
                inline_words,
            } => {
                if !inline_words.is_empty() {
                    return Err(E::UnsupportedRecord("MaxwellReplay(inline_words)"));
                }
                let local_ch = self.local_channel(*channel)?;
                let slot = self
                    .channels
                    .get_mut(local_ch)
                    .map_err(|_| E::ResourceError("unknown channel"))?;
                let space = self
                    .spaces
                    .get(slot.local_space)
                    .ok()
                    .and_then(Option::as_ref)
                    .ok_or(E::ResourceError("unknown address_space"))?;
                let mut bus = ReplayGpuBus {
                    space,
                    ram: &mut self.ram,
                    syncpoints: &mut self.syncpoints,
                    gpu_time_ns: self.gpu_time_ns,
                };
                let _stats = slot
                    .executor
                    .submit_gpfifo_with_3d_sink(*work_seq, gpfifo_entries, &mut bus, sink_3d)
                    .map_err(|_| E::ResourceError("maxwell gpfifo replay submit failed"))?;
                if !slot.executor.is_parked() {
                    self.submits_ok = self.submits_ok.saturating_add(1);
                }
                self.gpu_time_ns = self.gpu_time_ns.saturating_add(1_000_000);
                self.run_parked(sink_3d)?;
            }
            R::Present {
                frame_id, layers, ..
            } => self.handle_present(*frame_id, layers)?,
            R::End => {}
            R::EngineState(_) => return Err(E::UnsupportedRecord("MaxwellReplay(EngineState)")),
            R::SmmuMap { .. } => return Err(E::UnsupportedRecord("SmmuMap")),
            R::SmmuUnmap { .. } => return Err(E::UnsupportedRecord("SmmuUnmap")),
            R::SemaphoreRegionChange { .. } => {
                return Err(E::UnsupportedRecord("SemaphoreRegionChange"));
            }
            R::ChannelResume { .. } => return Err(E::UnsupportedRecord("ChannelResume")),
        }
        Ok(())
    }

    fn handle_present(&mut self, frame_id: FrameId, layers: &[PresentLayer]) -> Result<(), E> {
        let [layer] = layers else {
            return Err(E::UnsupportedPresentLayer("expected 1 present layer"));
        };
        let bpp = layer.format.bytes_per_pixel();
        if !matches!(
            layer.format,
            PixelFormat::Rgba8Unorm | PixelFormat::Bgra8Unorm | PixelFormat::Rgba8Srgb
        ) {
            return Err(E::UnsupportedPresentLayer("unsupported pixel format"));
        }
        let raw_bytes_u64 = present_layer_raw_bytes(layer, bpp)?;
        let raw_len = ByteLen::new(raw_bytes_u64);
        let raw = match layer.backing {
            SurfaceBacking::GuestPhysical { paddr } => self
                .ram
                .read_backing_segments(&[(paddr, raw_len)], raw_len)?,
            SurfaceBacking::GpuVirtual {
                address_space,
                gpu_va,
            } => {
                let local = self.local_space(address_space)?;
                let segs = resolve_mapped_backing(
                    self.gmmu(local)?,
                    "maxwell_present_layer",
                    gpu_va,
                    raw_len,
                )?;
                self.ram.read_backing_segments(&segs, raw_len)?
            }
        };
        let (out_w, out_h, rgba) = decode_present_layer_rgba8(layer, &raw)?;
        self.frames.push(MaxwellReplayFrame {
            frame_id,
            width: out_w,
            height: out_h,
            pixel_hash: Xxh3Hash128::of(&rgba),
        });
        Ok(())
    }
}

fn present_layer_raw_bytes(layer: &PresentLayer, bpp: u32) -> Result<u64, E> {
    let total = match layer.layout {
        SurfaceMemoryLayout::Linear { stride_bytes } => {
            let row_min = layer
                .width
                .checked_mul(bpp)
                .ok_or(E::UnsupportedPresentLayer("linear row overflow"))?;
            if stride_bytes < row_min {
                return Err(E::UnsupportedPresentLayer("linear stride smaller than row"));
            }
            u64::from(stride_bytes)
                .checked_mul(u64::from(layer.height))
                .ok_or(E::UnsupportedPresentLayer("linear surface overflow"))?
        }
        SurfaceMemoryLayout::TegraBlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            if block_height_log2 > 5 || block_depth_log2 != 0 {
                return Err(E::UnsupportedPresentLayer(
                    "unsupported block-linear params",
                ));
            }
            let row_bytes = layer
                .width
                .checked_mul(bpp)
                .ok_or(E::UnsupportedPresentLayer("block-linear row overflow"))?;
            let gobs_x = row_bytes.div_ceil(GOB_WIDTH_BYTES);
            let block_rows = GOB_HEIGHT_ROWS << u32::from(block_height_log2);
            let blocks_y = layer.height.div_ceil(block_rows);
            let stride_gobs_bytes = u64::from(gobs_x)
                .checked_mul(u64::from(GOB_WIDTH_BYTES))
                .ok_or(E::UnsupportedPresentLayer("gob width overflow"))?;
            let aligned_height = u64::from(blocks_y)
                .checked_mul(u64::from(block_rows))
                .ok_or(E::UnsupportedPresentLayer("block height overflow"))?;
            stride_gobs_bytes
                .checked_mul(aligned_height)
                .ok_or(E::UnsupportedPresentLayer("block-linear size overflow"))?
        }
    };
    if total > MAX_PRESENT_DECODE_BYTES {
        return Err(E::UnsupportedPresentLayer(
            "present surface size out of range",
        ));
    }
    Ok(total)
}

fn decode_present_layer_rgba8(layer: &PresentLayer, raw: &[u8]) -> Result<(u32, u32, Vec<u8>), E> {
    let bpp = layer.format.bytes_per_pixel();
    let linear_row_bytes = usize::try_from(
        layer
            .width
            .checked_mul(bpp)
            .ok_or(E::UnsupportedPresentLayer("row overflow"))?,
    )
    .map_err(|_| E::UnsupportedPresentLayer("row exceeds usize"))?;
    let total_linear = linear_row_bytes
        .checked_mul(usize::try_from(layer.height).unwrap_or(usize::MAX))
        .ok_or(E::UnsupportedPresentLayer("linear size overflow"))?;

    let mut linear = vec![0_u8; total_linear];
    let src_stride = match layer.layout {
        SurfaceMemoryLayout::Linear { stride_bytes } => {
            let s = usize::try_from(stride_bytes)
                .map_err(|_| E::UnsupportedPresentLayer("stride exceeds usize"))?;
            for y in 0..usize::try_from(layer.height).unwrap_or(0) {
                let src_off = y.saturating_mul(s);
                let dst_off = y.saturating_mul(linear_row_bytes);
                let Some(src_row) = raw.get(src_off..src_off.saturating_add(linear_row_bytes))
                else {
                    return Err(E::UnsupportedPresentLayer(
                        "truncated linear present buffer",
                    ));
                };
                if let Some(dst_row) =
                    linear.get_mut(dst_off..dst_off.saturating_add(linear_row_bytes))
                {
                    dst_row.copy_from_slice(src_row);
                }
            }
            linear_row_bytes
        }
        SurfaceMemoryLayout::TegraBlockLinear {
            block_height_log2,
            block_depth_log2: _,
        } => {
            let row_bytes = layer.width.saturating_mul(bpp);
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: layer.height,
                    depth: 1,
                    block_height_log2,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: row_bytes,
                num_lines: layer.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect(&mut linear, raw, rect)
                .map_err(|_| E::UnsupportedPresentLayer("block-linear unswizzle failed"))?;
            linear_row_bytes
        }
    };

    let crop = layer.crop;
    let out_w = crop.width;
    let out_h = crop.height;
    let bpp_usize = usize::try_from(bpp).unwrap_or(4);
    let out_bytes = usize::try_from(out_w)
        .unwrap_or(0)
        .checked_mul(usize::try_from(out_h).unwrap_or(0))
        .and_then(|px| px.checked_mul(4))
        .ok_or(E::UnsupportedPresentLayer("output RGBA size overflow"))?;
    let mut rgba = vec![0_u8; out_bytes];
    let swap_rb = layer.format == PixelFormat::Bgra8Unorm;
    let flip_v = matches!(layer.transform, PresentTransform::FlipV);
    let flip_h = matches!(layer.transform, PresentTransform::FlipH);
    if !matches!(
        layer.transform,
        PresentTransform::Identity | PresentTransform::FlipV | PresentTransform::FlipH
    ) {
        return Err(E::UnsupportedPresentLayer("unsupported present transform"));
    }
    let dst_width = usize::try_from(out_w).unwrap_or(0);
    let dst_height = usize::try_from(out_h).unwrap_or(0);
    let crop_x = usize::try_from(crop.x).unwrap_or(0);
    let crop_y = usize::try_from(crop.y).unwrap_or(0);
    for dy in 0..dst_height {
        let sy = crop_y.saturating_add(if flip_v {
            dst_height.saturating_sub(1).saturating_sub(dy)
        } else {
            dy
        });
        for dx in 0..dst_width {
            let sx = crop_x.saturating_add(if flip_h {
                dst_width.saturating_sub(1).saturating_sub(dx)
            } else {
                dx
            });
            let soff = sy
                .saturating_mul(src_stride)
                .saturating_add(sx.saturating_mul(bpp_usize));
            let doff = dy
                .saturating_mul(dst_width)
                .saturating_add(dx)
                .saturating_mul(4);
            if let (Some(&[b0, b1, b2, b3]), Some(dst)) = (
                linear.get(soff..soff.saturating_add(4)),
                rgba.get_mut(doff..doff.saturating_add(4)),
            ) {
                let px = if swap_rb {
                    [b2, b1, b0, b3]
                } else {
                    [b0, b1, b2, b3]
                };
                dst.copy_from_slice(&px);
            }
        }
    }
    Ok((out_w, out_h, rgba))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, FrameId, GpuVAddr, GuestPAddr, Platform,
        TitleId, WorkSeq,
    };

    use super::{
        LiveTraceRecorder, MaxwellTraceReplaySession, RecordFromConfig, ReplayLimits,
        is_maxwell_gpfifo_trace,
    };
    use crate::maxwell::FailClosed3dSink;
    use crate::pipeline::PipelineError;
    use crate::vrtrace::{
        PixelFormat, PresentLayer, PresentTransform, SurfaceBacking, SurfaceMemoryLayout,
        SurfaceRect, VrTraceCodec, VrTraceLimits, VrTraceMetadata, decode_trace, encode_trace,
    };
    use viberden_hw_spec::maxwell::MaxwellEngineClass;

    fn test_meta() -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch1,
            title_id: TitleId::new(0x0100_0000_0000_1234),
            trace_revision: 1,
            producer_build: String::from("viberden-test"),
            memory_layout: String::from("4gb"),
            effective_policies: String::from("shader_cache=exact"),
            surface_width: 4,
            surface_height: 4,
        }
    }

    fn test_method_hdr(subchannel: u32, method: u32, count: u32, inc: bool) -> u32 {
        let mode = if inc { 1_u32 } else { 3_u32 };
        (mode << 29) | ((count & 0x1FFF) << 16) | ((subchannel & 7) << 13) | (method & 0x1FFF)
    }

    fn test_gpfifo_entry(gpu_va: u64, words: u32) -> u64 {
        (gpu_va & 0xFF_FFFF_FFFC) | (u64::from(words) << 42)
    }

    fn build_dma_copy_pushbuffer(src_va: u64, dst_va: u64, len: u32) -> Vec<u8> {
        let words = [
            // Bind subchannel 4 to MaxwellDma (0xB0B5).
            test_method_hdr(4, 0x0000, 1, false),
            MaxwellEngineClass::MaxwellDma as u32,
            // Source/destination addresses (0x0100..0x0103), line_length_in (0x0106), launch (0x00C0).
            test_method_hdr(4, 0x0100, 4, true),
            u32::try_from(src_va >> 32).unwrap(),
            u32::try_from(src_va & 0xFFFF_FFFF).unwrap(),
            u32::try_from(dst_va >> 32).unwrap(),
            u32::try_from(dst_va & 0xFFFF_FFFF).unwrap(),
            test_method_hdr(4, 0x0106, 1, false),
            len,
            // LaunchDma: data_transfer_type=NonPipelined(2), src_linear(1<<7), dst_linear(1<<8).
            test_method_hdr(4, 0x00C0, 1, false),
            2 | (1 << 7) | (1 << 8),
        ];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn live_capture_dma_two_frames_replays_and_round_trips_from_frame_2() {
        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let mut rec = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        let sp = rec.primary_space();

        let pb_va = 0x10_0000_u64;
        let src_va = 0x20_0000_u64;
        let dst_va = 0x30_0000_u64;
        let pb_phys = GuestPAddr::new(0x1000);
        let src_phys = GuestPAddr::new(0x2000);
        let dst_phys = GuestPAddr::new(0x3000);

        rec.sync_gpu_mapping(GpuVAddr::new(pb_va), pb_phys, ByteLen::new(4096));
        rec.sync_gpu_mapping(GpuVAddr::new(src_va), src_phys, ByteLen::new(4096));
        rec.sync_gpu_mapping(GpuVAddr::new(dst_va), dst_phys, ByteLen::new(4096));

        let pb_bytes = build_dma_copy_pushbuffer(src_va, dst_va, 64);
        let gp_entry = test_gpfifo_entry(pb_va, u32::try_from(pb_bytes.len() / 4).unwrap());

        let frame1_pixels = [0x11_u8, 0x22, 0x33, 0xFF].repeat(16);
        let frame2_pixels = [0xAA_u8, 0xBB, 0xCC, 0xFF].repeat(16);

        let present_layer = PresentLayer {
            backing: SurfaceBacking::GpuVirtual {
                address_space: sp,
                gpu_va: GpuVAddr::new(dst_va),
            },
            layout: SurfaceMemoryLayout::Linear { stride_bytes: 16 },
            width: 4,
            height: 4,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            transform: PresentTransform::Identity,
        };

        // Frame 1
        rec.sync_cpu_bytes(pb_phys, &pb_bytes);
        rec.sync_cpu_bytes(src_phys, &frame1_pixels);
        rec.record_gpu_write(dst_phys, &frame1_pixels);
        rec.record_gpu_submit(ch, &[gp_entry]);
        rec.record_present(present_layer);

        // Frame 2
        rec.sync_cpu_bytes(src_phys, &frame2_pixels);
        rec.record_gpu_write(dst_phys, &frame2_pixels);
        rec.record_gpu_submit(ch, &[gp_entry]);
        rec.record_present(present_layer);
        assert_eq!(rec.recorded_frames(), 2);

        let doc = rec.finish().unwrap();
        assert!(is_maxwell_gpfifo_trace(&doc));

        // Wire encode/decode round-trip.
        let wire = encode_trace(&doc, VrTraceCodec::Lz4Chunks, &VrTraceLimits::default()).unwrap();
        let decoded = decode_trace(&wire, &VrTraceLimits::default()).unwrap();
        assert_eq!(decoded, doc);

        // Replay all 2 frames + record-from frame 2.
        let mut sink = FailClosed3dSink;
        let out_a = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(
                &decoded,
                &mut sink,
                Some(&RecordFromConfig {
                    from_frame: NonZeroU64::new(2).unwrap(),
                    producer_build: String::from("viberden-re"),
                }),
                None,
            )
            .unwrap();
        assert_eq!(out_a.frames.len(), 2);
        assert_eq!(out_a.submits_ok, 2);
        assert_ne!(out_a.frames[0].pixel_hash, out_a.frames[1].pixel_hash);
        assert_eq!(out_a.frames[0].frame_id, FrameId::new(1));
        assert_eq!(out_a.frames[1].frame_id, FrameId::new(2));

        // Replay the re-recorded trace starting from frame 2 and confirm identical pixel hash.
        let re_doc = out_a.recorded_trace.expect("re-recorded trace");
        let out_b = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&re_doc, &mut sink, None, None)
            .unwrap();
        assert_eq!(out_b.frames.len(), 1);
        assert_eq!(out_b.frames[0].width, out_a.frames[1].width);
        assert_eq!(out_b.frames[0].height, out_a.frames[1].height);
        assert_eq!(out_b.frames[0].pixel_hash, out_a.frames[1].pixel_hash);

        // Out-of-range record-from and frame_limit fail closed.
        let oob_rec = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(
                &decoded,
                &mut sink,
                Some(&RecordFromConfig {
                    from_frame: NonZeroU64::new(3).unwrap(),
                    producer_build: String::from("viberden-re"),
                }),
                None,
            );
        assert!(matches!(
            oob_rec,
            Err(PipelineError::RecordFromOutOfRange(3, 2))
        ));

        let oob_lim = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&decoded, &mut sink, None, Some(NonZeroU64::new(3).unwrap()));
        assert!(matches!(
            oob_lim,
            Err(PipelineError::FrameLimitExceedsTrace(3, 2))
        ));
    }

    #[test]
    fn a_channel_that_waits_for_another_one_runs_after_its_release() {
        use crate::vrtrace::{AddressSpaceKind, VrTraceRecord as R, VrTraceWriter, Xxh3Hash128};
        use viberden_hw_spec::maxwell::puller_method::{
            SEMAPHORE_ADDRESS_HIGH, SEMAPHORE_SEQUENCE, SEMAPHORE_TRIGGER,
        };

        const SIGNAL: u32 = 0x25;
        let space = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let consumer = ChannelHandle::from_raw_parts(1, 1).unwrap();
        // Waits for the producer and releases the consumer, which comes before it in the replay. Then
        // it waits for the same value once more.
        let middle = ChannelHandle::from_raw_parts(2, 1).unwrap();
        let producer = ChannelHandle::from_raw_parts(3, 1).unwrap();
        let (consumer_pb, producer_pb, sem, src, dst) = (0x1000, 0x2000, 0x3000, 0x4000, 0x5000);
        let (middle_pb, middle_sem) = (0x2800, 0x3800);
        let semaphore = |at: u64, trigger: u32, value: u32| -> Vec<u8> {
            [
                test_method_hdr(0, u32::from(SEMAPHORE_ADDRESS_HIGH), 2, true),
                0,
                u32::try_from(at).unwrap(),
                test_method_hdr(0, u32::from(SEMAPHORE_SEQUENCE), 1, true),
                value,
                test_method_hdr(0, u32::from(SEMAPHORE_TRIGGER), 1, true),
                trigger,
            ]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
        };
        let consumer_bytes = [
            semaphore(sem, 1, SIGNAL),
            build_dma_copy_pushbuffer(src, dst, 64),
        ]
        .concat();
        let middle_bytes = [
            semaphore(middle_sem, 1, SIGNAL),
            semaphore(sem, 2, SIGNAL),
            semaphore(middle_sem, 2, 0),
            semaphore(middle_sem, 1, SIGNAL),
        ]
        .concat();
        let release = semaphore(middle_sem, 2, SIGNAL);
        let pixels = [0x11_u8, 0x22, 0x33, 0xFF].repeat(16);

        let mut w = VrTraceWriter::new(test_meta(), VrTraceLimits::default()).unwrap();
        w.push_record(R::AddressSpaceCreate {
            space,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        w.push_record(R::GmmuMap {
            space,
            gpu_va: GpuVAddr::new(0x1000),
            paddr: GuestPAddr::new(0x1000),
            len: ByteLen::new(0x5000),
        })
        .unwrap();
        for channel in [consumer, middle, producer] {
            w.push_record(R::ChannelCreate {
                channel,
                address_space: space,
            })
            .unwrap();
        }
        w.push_record(R::SnapshotEnd).unwrap();
        for (at, bytes) in [
            (consumer_pb, &consumer_bytes),
            (middle_pb, &middle_bytes),
            (producer_pb, &release),
            (src, &pixels),
        ] {
            w.push_record(R::CpuWrite {
                paddr: GuestPAddr::new(at),
                work_seq: WorkSeq::ZERO,
                bytes: bytes.clone(),
            })
            .unwrap();
        }
        for (frame, channel, at, bytes) in [
            (1, consumer, consumer_pb, &consumer_bytes),
            (2, middle, middle_pb, &middle_bytes),
            (3, producer, producer_pb, &release),
            (4, producer, producer_pb, &release),
        ] {
            w.push_record(R::GpuSubmit {
                channel,
                work_seq: WorkSeq::new(frame),
                gpfifo_entries: vec![test_gpfifo_entry(
                    at,
                    u32::try_from(bytes.len() / 4).unwrap(),
                )],
                inline_words: Vec::new(),
            })
            .unwrap();
            w.push_record(R::Present {
                frame_id: FrameId::new(frame),
                layers: vec![PresentLayer {
                    backing: SurfaceBacking::GuestPhysical {
                        paddr: GuestPAddr::new(dst),
                    },
                    layout: SurfaceMemoryLayout::Linear { stride_bytes: 16 },
                    width: 4,
                    height: 4,
                    format: PixelFormat::Rgba8Unorm,
                    crop: SurfaceRect {
                        x: 0,
                        y: 0,
                        width: 4,
                        height: 4,
                    },
                    transform: PresentTransform::Identity,
                }],
                fences: Vec::new(),
            })
            .unwrap();
        }
        w.push_record(R::End).unwrap();
        let doc = w.finish().unwrap();
        let replay = |from: Option<u64>, frames: Option<u64>| {
            let from = from.map(|frame| RecordFromConfig {
                from_frame: NonZeroU64::new(frame).unwrap(),
                producer_build: String::from("viberden-test"),
            });
            MaxwellTraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(
                    &doc,
                    &mut FailClosed3dSink,
                    from.as_ref(),
                    frames.and_then(NonZeroU64::new),
                )
        };

        let out = replay(None, None).unwrap();
        assert_eq!(out.submits_ok, 4);
        assert_eq!(out.parked, []);
        assert_eq!(out.frames[2].pixel_hash, Xxh3Hash128::of(&pixels));
        assert_ne!(out.frames[1].pixel_hash, out.frames[2].pixel_hash);

        // A trace cut before the release says which channel still waits and for what.
        let cut = replay(None, Some(1)).unwrap();
        assert_eq!(cut.submits_ok, 0);
        assert_eq!(cut.parked.len(), 1);
        assert_eq!(cut.parked[0].1.payload, SIGNAL);
        assert!(replay(Some(2), None).is_err());
    }

    #[test]
    fn live_recorder_from_frame_2_and_bgra_flipv_present_decode() {
        let mut rec = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(2).unwrap(),
        )
        .unwrap();
        let fb_pa = GuestPAddr::new(0x4000);
        // 2x2 BGRA8 image (top row red in BGRA = [0,0,255,255], bottom row blue = [255,0,0,255]).
        let bgra_f1 = [
            0_u8, 0, 255, 255, 0, 0, 255, 255, 255, 0, 0, 255, 255, 0, 0, 255,
        ];
        let bgra_f2 = [
            0_u8, 255, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255,
        ];
        let layer = PresentLayer {
            backing: SurfaceBacking::GuestPhysical { paddr: fb_pa },
            layout: SurfaceMemoryLayout::Linear { stride_bytes: 8 },
            width: 2,
            height: 2,
            format: PixelFormat::Bgra8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            },
            transform: PresentTransform::FlipV,
        };
        rec.sync_cpu_bytes(fb_pa, &bgra_f1);
        rec.record_present(layer);
        assert_eq!(rec.recorded_frames(), 0);
        rec.sync_cpu_bytes(fb_pa, &bgra_f2);
        rec.record_present(layer);
        assert_eq!(rec.recorded_frames(), 1);
        let doc = rec.finish().unwrap();
        assert!(is_maxwell_gpfifo_trace(&doc));

        let mut sink = FailClosed3dSink;
        let out = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc, &mut sink, None, None)
            .unwrap();
        assert_eq!(out.frames.len(), 1);
        // After FlipV + BGRA->RGBA: top row is red [255,0,0,255], bottom row is green [0,255,0,255].
        let expected_rgba = [
            255_u8, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255,
        ];
        assert_eq!(
            out.frames[0].pixel_hash,
            crate::vrtrace::Xxh3Hash128::of(&expected_rgba)
        );
        assert_eq!(doc.metadata().surface_width, 2);
        assert_eq!(doc.metadata().surface_height, 2);
    }

    #[test]
    fn maxwell_replay_edges_cover_synthetic_gate_bus_helpers_and_present_bounds() {
        use std::collections::BTreeMap;
        use viberden_memory_model::{DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MappingEpochClock};
        use viberden_types::AddressSpaceHandle;

        use super::ReplayGpuBus;
        use crate::maxwell::GpuMemoryBus as _;
        use crate::replay::ram::GuestSparseRam;
        use crate::synthetic::{SYNTHETIC_ENGINE_CLASS, build_synthetic_clear_quad_trace};
        use crate::vrtrace::{AddressSpaceKind, EngineState, VrTraceRecord as R, VrTraceWriter};

        // 1. `is_maxwell_gpfifo_trace` returns false for synthetic traces and empty traces.
        let syn_doc = build_synthetic_clear_quad_trace(1, 4, 4).unwrap();
        assert!(!is_maxwell_gpfifo_trace(&syn_doc));

        let sp = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let mut w_empty = VrTraceWriter::new(test_meta(), VrTraceLimits::default()).unwrap();
        w_empty
            .push_record(R::AddressSpaceCreate {
                space: sp,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        w_empty.push_record(R::SnapshotEnd).unwrap();
        w_empty.push_record(R::End).unwrap();
        assert!(!is_maxwell_gpfifo_trace(&w_empty.finish().unwrap()));

        let mut w_syn_present = VrTraceWriter::new(test_meta(), VrTraceLimits::default()).unwrap();
        w_syn_present
            .push_record(R::AddressSpaceCreate {
                space: sp,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        w_syn_present
            .push_record(R::ChannelCreate {
                channel: ch,
                address_space: sp,
            })
            .unwrap();
        w_syn_present
            .push_record(R::EngineState(Box::new(EngineState {
                channel: ch,
                subchannel: 0,
                engine_class: SYNTHETIC_ENGINE_CLASS,
                qmd_addr: None,
                regs: Vec::new(),
                macro_ram: Vec::new(),
                macro_positions: Vec::new(),
            })))
            .unwrap();
        w_syn_present.push_record(R::SnapshotEnd).unwrap();
        w_syn_present
            .push_record(R::Present {
                frame_id: FrameId::new(1),
                layers: vec![PresentLayer {
                    backing: SurfaceBacking::GuestPhysical {
                        paddr: GuestPAddr::new(0x1000),
                    },
                    layout: SurfaceMemoryLayout::Linear { stride_bytes: 16 },
                    width: 4,
                    height: 4,
                    format: PixelFormat::Rgba8Unorm,
                    crop: SurfaceRect {
                        x: 0,
                        y: 0,
                        width: 4,
                        height: 4,
                    },
                    transform: PresentTransform::Identity,
                }],
                fences: Vec::new(),
            })
            .unwrap();
        w_syn_present.push_record(R::End).unwrap();
        assert!(!is_maxwell_gpfifo_trace(&w_syn_present.finish().unwrap()));

        // 2. Direct `ReplayGpuBus` coverage (increment_syncpoint, timestamp_ns, resolve_backing_ranges).
        let clock = MappingEpochClock::new();
        let mut gmmu = GmmuAddressSpace::with_config(sp, clock, 40, DEFAULT_MAX_MAPPINGS).unwrap();
        gmmu.map(
            GpuVAddr::new(0x10_0000),
            GuestPAddr::new(0x5000),
            ByteLen::new(4096),
        )
        .unwrap();
        let mut ram = GuestSparseRam::new(1024 * 1024);
        let mut syncpoints = BTreeMap::new();
        let mut bus = ReplayGpuBus {
            space: &gmmu,
            ram: &mut ram,
            syncpoints: &mut syncpoints,
            gpu_time_ns: 42,
        };
        assert_eq!(bus.timestamp_ns(), 42);
        bus.increment_syncpoint(5).unwrap();
        let mut ranges = Vec::new();
        bus.resolve_backing_ranges(GpuVAddr::new(0x10_0000), 64, &mut ranges)
            .unwrap();
        assert_eq!(ranges, vec![(0x5000, 64)]);
        assert_eq!(syncpoints.get(&5), Some(&1));
    }

    #[test]
    fn maxwell_replay_recorder_edges_and_present_bounds() {
        use crate::vrtrace::VrTraceRecord as R;

        // 1. `LiveTraceRecorder`: syncpoints, zero-page suppression, sub-page GPU write dedup,
        //    dynamic GmmuUnmap/GmmuMap forwarding, producer_build, and max_frames boundaries.
        let mut rec = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(2).unwrap(),
        )
        .unwrap();
        let rsp = rec.primary_space();
        rec.record_syncpoint(3, 7);
        rec.sync_gpu_mapping(
            GpuVAddr::new(0x40_0000),
            GuestPAddr::new(0x6000),
            ByteLen::new(4096),
        );
        // Zero-only GPU write creates an all-zero page in snapshot_ram (must be skipped in finish).
        rec.record_gpu_write(GuestPAddr::new(0x8000), &[0_u8; 16]);
        // Non-zero sub-page GPU write before cut; subsequent identical sync_cpu_bytes must not emit CpuWrite.
        rec.record_gpu_write(GuestPAddr::new(0x6004), &[1, 2, 3, 4]);
        rec.sync_cpu_bytes(GuestPAddr::new(0x6004), &[1, 2, 3, 4]);
        let phys_layer = PresentLayer {
            backing: SurfaceBacking::GpuVirtual {
                address_space: rsp,
                gpu_va: GpuVAddr::new(0x40_0000),
            },
            layout: SurfaceMemoryLayout::Linear { stride_bytes: 16 },
            width: 4,
            height: 4,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            transform: PresentTransform::Identity,
        };
        // Frame 1 (pre-cut)
        rec.record_present(phys_layer);
        // Frame 2 (recorded): remap 0x40_0000 to new physical page 0x7000 -> emits GmmuUnmap + GmmuMap.
        rec.sync_gpu_mapping(
            GpuVAddr::new(0x40_0000),
            GuestPAddr::new(0x7000),
            ByteLen::new(4096),
        );
        // Repeating the identical mapping while recording must NOT emit duplicate unmap/map.
        rec.sync_gpu_mapping(
            GpuVAddr::new(0x40_0000),
            GuestPAddr::new(0x7000),
            ByteLen::new(4096),
        );
        rec.sync_cpu_bytes(GuestPAddr::new(0x7000), &[0xEE_u8; 64]);
        // GPU write at sub-page offset during active recording suppresses redundant CpuWrite.
        rec.record_gpu_write(GuestPAddr::new(0x7044), &[9, 8, 7, 6]);
        rec.sync_cpu_bytes(GuestPAddr::new(0x7044), &[9, 8, 7, 6]);
        rec.record_present(phys_layer);
        // Frame 3 (recorded)
        rec.sync_cpu_bytes(GuestPAddr::new(0x7000), &[0xDD_u8; 64]);
        rec.record_present(phys_layer);

        let doc = rec.finish().unwrap();
        assert!(
            doc.snapshot_records()
                .iter()
                .any(|r| matches!(r, R::SyncpointSnapshot { syncpoints } if syncpoints.len() == 1))
        );
        assert_eq!(
            doc.stream_records()
                .iter()
                .filter(|r| matches!(r, R::GmmuMap { .. }))
                .count(),
            1
        );
        assert!(
            !doc.stream_records()
                .iter()
                .any(|r| matches!(r, R::CpuWrite { paddr, .. } if paddr.get() == 0x7044))
        );

        // Re-record from frame 1 (captures 2 frames) and verify GmmuUnmap/GmmuMap/SyncpointSnapshot/producer_build.
        let mut sink = FailClosed3dSink;
        let out_rt = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(
                &doc,
                &mut sink,
                Some(&RecordFromConfig {
                    from_frame: NonZeroU64::new(1).unwrap(),
                    producer_build: String::from("viberden-re-build"),
                }),
                None,
            )
            .unwrap();
        let re_doc = out_rt.recorded_trace.unwrap();
        assert_eq!(re_doc.metadata().producer_build, "viberden-re-build");
        assert!(
            re_doc
                .snapshot_records()
                .iter()
                .any(|r| matches!(r, R::SyncpointSnapshot { .. }))
        );
        assert!(
            re_doc
                .stream_records()
                .iter()
                .any(|r| matches!(r, R::GmmuUnmap { .. }))
        );
        assert!(
            re_doc
                .stream_records()
                .iter()
                .any(|r| matches!(r, R::GmmuMap { .. }))
        );

        // Exact max_frames = 1 and max_frames = 2 on a 2-frame trace.
        let out_one = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc, &mut sink, None, Some(NonZeroU64::new(1).unwrap()))
            .unwrap();
        assert_eq!(out_one.frames.len(), 1);
        let out_two = MaxwellTraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc, &mut sink, None, Some(NonZeroU64::new(2).unwrap()))
            .unwrap();
        assert_eq!(out_two.frames.len(), 2);

        // `LiveTraceRecorder::finish` fails closed when frames_seen < from_frame.
        let rec_zero = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            rec_zero.finish(),
            Err(PipelineError::RecordFromOutOfRange(1, 0))
        ));
    }

    #[test]
    fn maxwell_replay_present_layer_raw_bytes_and_size_cap() {
        use super::{MAX_PRESENT_DECODE_BYTES, present_layer_raw_bytes};
        use crate::vrtrace::{AddressSpaceKind, VrTraceRecord as R, VrTraceWriter};
        use viberden_types::AddressSpaceHandle;

        let sp = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let mut sink = FailClosed3dSink;
        // `present_layer_raw_bytes` and `MAX_PRESENT_DECODE_BYTES` boundaries.
        let mk_layer = |width: u32, height: u32, layout: SurfaceMemoryLayout| PresentLayer {
            backing: SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::new(0x1000),
            },
            layout,
            width,
            height,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            transform: PresentTransform::Identity,
        };
        assert_eq!(
            present_layer_raw_bytes(
                &mk_layer(4, 4, SurfaceMemoryLayout::Linear { stride_bytes: 20 }),
                4
            )
            .unwrap(),
            80
        );
        assert!(
            present_layer_raw_bytes(
                &mk_layer(4, 4, SurfaceMemoryLayout::Linear { stride_bytes: 12 }),
                4
            )
            .is_err()
        );
        assert_eq!(
            present_layer_raw_bytes(
                &mk_layer(
                    4,
                    2,
                    SurfaceMemoryLayout::TegraBlockLinear {
                        block_height_log2: 4,
                        block_depth_log2: 0
                    }
                ),
                4
            )
            .unwrap(),
            8192
        );
        assert_eq!(
            present_layer_raw_bytes(
                &mk_layer(
                    4,
                    2,
                    SurfaceMemoryLayout::TegraBlockLinear {
                        block_height_log2: 5,
                        block_depth_log2: 0
                    }
                ),
                4
            )
            .unwrap(),
            16384
        );
        assert!(
            present_layer_raw_bytes(
                &mk_layer(
                    4,
                    2,
                    SurfaceMemoryLayout::TegraBlockLinear {
                        block_height_log2: 6,
                        block_depth_log2: 0
                    }
                ),
                4
            )
            .is_err()
        );
        assert!(
            present_layer_raw_bytes(
                &mk_layer(
                    4,
                    2,
                    SurfaceMemoryLayout::TegraBlockLinear {
                        block_height_log2: 4,
                        block_depth_log2: 1
                    }
                ),
                4
            )
            .is_err()
        );

        // Exact MAX_PRESENT_DECODE_BYTES (4096x4096 RGBA8 = 64 MiB) succeeds; +1 row fails closed.
        let exact_max_layer = mk_layer(
            4096,
            4096,
            SurfaceMemoryLayout::Linear {
                stride_bytes: 4096 * 4,
            },
        );
        assert_eq!(
            present_layer_raw_bytes(&exact_max_layer, 4).unwrap(),
            MAX_PRESENT_DECODE_BYTES
        );

        let mut w_big = VrTraceWriter::new(test_meta(), VrTraceLimits::default()).unwrap();
        w_big
            .push_record(R::AddressSpaceCreate {
                space: sp,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        w_big.push_record(R::SnapshotEnd).unwrap();
        let big_layer = mk_layer(
            4097,
            4096,
            SurfaceMemoryLayout::Linear {
                stride_bytes: 4097 * 4,
            },
        );
        assert!(matches!(
            present_layer_raw_bytes(&big_layer, 4),
            Err(PipelineError::UnsupportedPresentLayer(_))
        ));
        w_big
            .push_record(R::Present {
                frame_id: FrameId::new(1),
                layers: vec![big_layer],
                fences: Vec::new(),
            })
            .unwrap();
        w_big.push_record(R::End).unwrap();
        let big_doc = w_big.finish().unwrap();
        assert!(matches!(
            MaxwellTraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&big_doc, &mut sink, None, None),
            Err(PipelineError::UnsupportedPresentLayer(_))
        ));
    }

    #[test]
    fn live_trace_recorder_tracks_capture_drops_and_fails_closed_on_finish() {
        let present = || PresentLayer {
            width: 4,
            height: 4,
            format: PixelFormat::Rgba8Unorm,
            transform: PresentTransform::Identity,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            backing: SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::new(0x1000),
            },
            layout: SurfaceMemoryLayout::Linear { stride_bytes: 16 },
        };

        // Clean capture keeps trace_capture_drops == 0 and succeeds.
        let mut clean = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        clean.sync_gpu_mapping(
            GpuVAddr::new(0x10_0000),
            GuestPAddr::new(0x20_0000),
            ByteLen::new(4096),
        );
        clean.record_present(present());
        assert_eq!(clean.trace_capture_drops(), 0);
        assert!(clean.finish().is_ok());

        // Overflowing gpu_va + len increments trace_capture_drops and fails finish().
        let mut ov = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        ov.sync_gpu_mapping(
            GpuVAddr::new(u64::MAX - 0x100),
            GuestPAddr::new(0x20_0000),
            ByteLen::new(4096),
        );
        ov.record_present(present());
        assert_eq!(ov.trace_capture_drops(), 1);
        assert!(matches!(ov.finish(), Err(PipelineError::ResourceError(_))));

        // Underflowing paddr - page_offset increments trace_capture_drops and fails finish().
        let mut uf = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        uf.sync_gpu_mapping(
            GpuVAddr::new(0x10_0200),
            GuestPAddr::new(0x100),
            ByteLen::new(4096),
        );
        uf.record_present(present());
        assert_eq!(uf.trace_capture_drops(), 1);
        assert!(matches!(uf.finish(), Err(PipelineError::ResourceError(_))));

        // Misaligned pa_start increments trace_capture_drops and fails finish().
        let mut mis = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        mis.sync_gpu_mapping(
            GpuVAddr::new(0x10_0000),
            GuestPAddr::new(0x20_0100),
            ByteLen::new(4096),
        );
        mis.record_present(present());
        assert_eq!(mis.trace_capture_drops(), 1);
        assert!(matches!(mis.finish(), Err(PipelineError::ResourceError(_))));

        // Explicit record_capture_drop increments beyond 1 and fails finish().
        let mut manual = LiveTraceRecorder::new(
            test_meta(),
            VrTraceLimits::default(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        manual.record_capture_drop();
        manual.record_capture_drop();
        manual.record_present(present());
        assert_eq!(manual.trace_capture_drops(), 2);
        assert!(matches!(
            manual.finish(),
            Err(PipelineError::ResourceError(_))
        ));
    }
}
