//! Pure `--record-from K` fresh-snapshot capture and stream re-recording (`docs/architecture.md`).

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use viberden_types::{ByteLen, FrameId, GpuVAddr, SpanSegment, WorkSeq};

use super::TraceReplaySession;
use super::ram::{MaterializationBudget, to_u64};
use crate::pipeline::PipelineError as E;
use crate::synthetic::SYNTHETIC_ENGINE_CLASS;
use crate::vrtrace::{
    AddressSpaceKind, EngineState, MacroPosition, PresentLayer, RegWrite, SurfaceBacking,
    SyncpointState, VrTraceDocument, VrTraceLimits, VrTraceMetadata, VrTraceRecord, VrTraceWriter,
};
use viberden_types::DepTicket;

/// Configuration for `--record-from K` pure trace re-recording (`from_frame` is 1-based ordinal).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordFromConfig {
    pub from_frame: NonZeroU64,
    pub producer_build: String,
}

fn vec_bytes<T>(len: usize) -> Option<u64> {
    to_u64(len).checked_mul(to_u64(size_of::<T>()))
}

/// Computes the materialized byte footprint of one [`VrTraceRecord`] (struct + heap payload)
/// using checked arithmetic so the recorder charges before cloning or pushing.
pub(super) fn trace_record_materialized_bytes(rec: &VrTraceRecord) -> Option<u64> {
    use VrTraceRecord as R;
    let base = to_u64(size_of::<VrTraceRecord>());
    let extra = match rec {
        R::EngineState(es) => to_u64(size_of::<EngineState>())
            .checked_add(vec_bytes::<RegWrite>(es.regs.len())?)?
            .checked_add(vec_bytes::<u32>(es.macro_ram.len())?)?
            .checked_add(vec_bytes::<MacroPosition>(es.macro_positions.len())?)?,
        R::MemoryBlob { data, .. } => to_u64(data.len()),
        R::SyncpointSnapshot { syncpoints } => vec_bytes::<SyncpointState>(syncpoints.len())?,
        R::CpuWrite { bytes, .. } => to_u64(bytes.len()),
        R::GpuSubmit {
            gpfifo_entries,
            inline_words,
            ..
        } => vec_bytes::<u64>(gpfifo_entries.len())?
            .checked_add(vec_bytes::<u32>(inline_words.len())?)?,
        R::Present { layers, fences, .. } => vec_bytes::<PresentLayer>(layers.len())?
            .checked_add(vec_bytes::<DepTicket>(fences.len())?)?,
        R::AddressSpaceCreate { .. }
        | R::GmmuMap { .. }
        | R::SmmuMap { .. }
        | R::ChannelCreate { .. }
        | R::MemoryRangeRef { .. }
        | R::SnapshotEnd
        | R::GmmuUnmap { .. }
        | R::SmmuUnmap { .. }
        | R::SemaphoreRegionChange { .. }
        | R::ChannelResume { .. }
        | R::End => 0,
    };
    base.checked_add(extra)
}

fn push_budgeted_record(
    writer: &mut VrTraceWriter,
    budget: &mut MaterializationBudget,
    frame_ordinal: u64,
    rec: VrTraceRecord,
) -> Result<(), E> {
    let bytes = trace_record_materialized_bytes(&rec).unwrap_or(u64::MAX);
    budget.charge_bytes(bytes, frame_ordinal)?;
    writer.push_record(rec)?;
    Ok(())
}

fn export_snapshot_spaces(
    writer: &mut VrTraceWriter,
    sess: &mut TraceReplaySession,
    frame_ordinal: u64,
) -> Result<(), E> {
    use VrTraceRecord as R;
    let budget = &mut sess.budget;
    for &space in &sess.st.space_order {
        let gmmu = sess
            .spaces
            .get(space)
            .ok()
            .and_then(Option::as_ref)
            .ok_or(E::ResourceError("unknown address_space"))?;
        push_budgeted_record(
            writer,
            budget,
            frame_ordinal,
            R::AddressSpaceCreate {
                space,
                kind: AddressSpaceKind::Gmmu,
                address_bits: gmmu.address_bits(),
            },
        )?;
        let iter = gmmu
            .translate_span(GpuVAddr::ZERO, ByteLen::new(gmmu.address_limit()))
            .map_err(|_| E::ResourceError("snapshot translate_span failed"))?;
        let mut cursor = 0_u64;
        for seg in iter {
            let len = seg.len();
            if let SpanSegment::Mapped { paddr, .. } = seg {
                push_budgeted_record(
                    writer,
                    budget,
                    frame_ordinal,
                    R::GmmuMap {
                        space,
                        gpu_va: GpuVAddr::new(cursor),
                        paddr,
                        len,
                    },
                )?;
            }
            cursor = cursor.saturating_add(len.get());
        }
    }
    Ok(())
}

/// Active `.vrtrace` v1 re-recorder writing a self-contained trace from ordinal frame `K`.
pub(super) struct TraceRecorder {
    writer: VrTraceWriter,
    work_seq_map: BTreeMap<WorkSeq, WorkSeq>,
    next_work_seq: u64,
    next_frame_id: u64,
}

impl TraceRecorder {
    /// Captures a fresh snapshot from the current [`TraceReplaySession`] state using uniform local
    /// handles for both snapshot and subsequent stream records.
    pub(super) fn open(
        orig_meta: &VrTraceMetadata,
        cfg: &RecordFromConfig,
        sess: &mut TraceReplaySession,
        frame_ordinal: u64,
    ) -> Result<Self, E> {
        use VrTraceRecord as R;
        let meta_bytes = to_u64(size_of::<VrTraceMetadata>())
            .checked_add(to_u64(cfg.producer_build.len()))
            .and_then(|n| n.checked_add(to_u64(orig_meta.memory_layout.len())))
            .and_then(|n| n.checked_add(to_u64(orig_meta.effective_policies.len())))
            .unwrap_or(u64::MAX);
        sess.budget.charge_bytes(meta_bytes, frame_ordinal)?;
        let meta = VrTraceMetadata {
            producer_build: cfg.producer_build.clone(),
            ..orig_meta.clone()
        };
        let mut writer = VrTraceWriter::new(meta, VrTraceLimits::default())?;
        export_snapshot_spaces(&mut writer, sess, frame_ordinal)?;
        let budget = &mut sess.budget;

        for &channel in &sess.st.channel_order {
            let ch = sess
                .channels
                .get(channel)
                .map_err(|_| E::ResourceError("unknown channel"))?;
            let address_space = ch.local_space;
            push_budgeted_record(
                &mut writer,
                budget,
                frame_ordinal,
                R::ChannelCreate {
                    channel,
                    address_space,
                },
            )?;
            push_budgeted_record(
                &mut writer,
                budget,
                frame_ordinal,
                R::EngineState(Box::new(EngineState {
                    channel,
                    subchannel: 0,
                    engine_class: SYNTHETIC_ENGINE_CLASS,
                    qmd_addr: None,
                    regs: ch.decoder.export_regs(),
                    macro_ram: Vec::new(),
                    macro_positions: Vec::new(),
                })),
            )?;
        }

        if !sess.st.syncpoints.is_empty() {
            let syncpoint_bytes = vec_bytes::<SyncpointState>(sess.st.syncpoints.len())
                .and_then(|extra| to_u64(size_of::<VrTraceRecord>()).checked_add(extra))
                .unwrap_or(u64::MAX);
            budget.charge_bytes(syncpoint_bytes, frame_ordinal)?;
            let syncpoints = sess
                .st
                .syncpoints
                .iter()
                .map(|(&id, &value)| SyncpointState { id, value })
                .collect();
            writer.push_record(R::SyncpointSnapshot { syncpoints })?;
        }

        sess.ram
            .export_to_writer(&mut writer, budget, frame_ordinal)?;
        push_budgeted_record(&mut writer, budget, frame_ordinal, R::SnapshotEnd)?;
        Ok(Self {
            writer,
            work_seq_map: BTreeMap::new(),
            next_work_seq: 1,
            next_frame_id: 1,
        })
    }

    fn map_work_seq(&mut self, orig: WorkSeq) -> WorkSeq {
        if let Some(&mapped) = self.work_seq_map.get(&orig) {
            return mapped;
        }
        let mapped = WorkSeq::new(self.next_work_seq);
        self.next_work_seq = self.next_work_seq.saturating_add(1);
        self.work_seq_map.insert(orig, mapped);
        mapped
    }

    /// Translates and records one stream record with local handles and dense `WorkSeq`/`FrameId`,
    /// charging `sess.budget` before cloning `rec`.
    pub(super) fn forward_record(
        &mut self,
        rec: &VrTraceRecord,
        sess: &mut TraceReplaySession,
        frame_ordinal: u64,
    ) -> Result<(), E> {
        use VrTraceRecord as R;
        match rec {
            R::End => return Ok(()),
            R::GmmuMap { .. }
            | R::GmmuUnmap { .. }
            | R::CpuWrite { .. }
            | R::GpuSubmit { .. }
            | R::Present { .. } => {}
            R::AddressSpaceCreate { .. }
            | R::ChannelCreate { .. }
            | R::EngineState(_)
            | R::MemoryBlob { .. }
            | R::MemoryRangeRef { .. }
            | R::SnapshotEnd
            | R::SyncpointSnapshot { .. }
            | R::SmmuMap { .. }
            | R::SmmuUnmap { .. }
            | R::SemaphoreRegionChange { .. }
            | R::ChannelResume { .. } => {
                return Err(E::UnsupportedRecord("unsupported record in trace recorder"));
            }
        }
        let rec_bytes = trace_record_materialized_bytes(rec).unwrap_or(u64::MAX);
        sess.budget.charge_bytes(rec_bytes, frame_ordinal)?;
        let mut out = rec.clone();
        match &mut out {
            R::GmmuMap { space, .. } | R::GmmuUnmap { space, .. } => {
                *space = sess.local_space(*space)?;
            }
            R::CpuWrite { work_seq, .. } => *work_seq = self.map_work_seq(*work_seq),
            R::GpuSubmit {
                channel, work_seq, ..
            } => {
                *channel = sess.local_channel(*channel)?;
                *work_seq = self.map_work_seq(*work_seq);
            }
            R::Present {
                frame_id, layers, ..
            } => {
                for layer in layers {
                    if let SurfaceBacking::GpuVirtual { address_space, .. } = &mut layer.backing {
                        *address_space = sess.local_space(*address_space)?;
                    }
                }
                *frame_id = FrameId::new(self.next_frame_id);
                self.next_frame_id = self.next_frame_id.saturating_add(1);
            }
            _ => {}
        }
        self.writer.push_record(out)?;
        Ok(())
    }

    pub(super) fn finish(
        mut self,
        budget: &mut MaterializationBudget,
        frame_ordinal: u64,
    ) -> Result<VrTraceDocument, E> {
        push_budgeted_record(&mut self.writer, budget, frame_ordinal, VrTraceRecord::End)?;
        Ok(self.writer.finish()?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;

    use viberden_policy::PresentFilterMode;
    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, FrameId, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr,
        ImageHandle, Platform, TitleId, WorkSeq,
    };

    use super::{RecordFromConfig, TraceRecorder};
    use crate::pipeline::{PipelineError, QuadVertex, RenderPacket};
    use crate::replay::{ReplayFramePackets, ReplayLimits, TraceReplaySession};
    use crate::synthetic::{
        SYNTHETIC_ENGINE_CLASS, build_synthetic_clear_quad_trace, encode_clear_color_words,
        encode_draw_quad_words, encode_quad_vertices_le, encode_set_target_words,
    };
    use crate::vrtrace::{
        AddressSpaceKind, EngineState, PixelFormat, PresentLayer, PresentTransform, SurfaceBacking,
        SurfaceMemoryLayout, SurfaceRect, SyncpointState, VrTraceCodec, VrTraceDocument,
        VrTraceLimits, VrTraceMetadata, VrTraceRecord, VrTraceWriter, decode_trace, encode_trace,
    };

    type CanonicalBacking = Vec<(GuestPAddr, ByteLen)>;

    #[derive(Debug, PartialEq)]
    struct PassSignature {
        target_backing: CanonicalBacking,
        width: u32,
        height: u32,
        clear_color: Option<[f32; 4]>,
    }

    #[derive(Debug, PartialEq)]
    struct PresentSignature {
        target_backing: CanonicalBacking,
        guest_rect: SurfaceRect,
        transform: PresentTransform,
        swapchain_width: u32,
        swapchain_height: u32,
        swapchain_format: PixelFormat,
        filter: PresentFilterMode,
    }

    #[derive(Debug, PartialEq)]
    struct FrameSignature {
        passes: Vec<PassSignature>,
        uploads: Vec<Vec<u8>>,
        draws: Vec<u32>,
        presents: Vec<PresentSignature>,
    }

    fn nz(v: u64) -> NonZeroU64 {
        NonZeroU64::new(v).unwrap()
    }

    /// Extracts observable rendering semantics (pass target identity/extent/clear, uploads, draws,
    /// and present target identity/crop/transform/extent/format/filter) independent of local handle
    /// numbering and `frame_id` so trace `A[K..]` and trace `B` compare cleanly (`I4`).
    fn frame_signature(
        frame: &ReplayFramePackets,
        backings: &BTreeMap<ImageHandle, CanonicalBacking>,
    ) -> FrameSignature {
        let mut passes = Vec::new();
        let mut uploads = Vec::new();
        let mut draws = Vec::new();
        let mut presents = Vec::new();
        for pkt in &frame.packets {
            match pkt {
                RenderPacket::BeginRenderPass {
                    target,
                    width,
                    height,
                    clear_color,
                } => passes.push(PassSignature {
                    target_backing: backings.get(target).unwrap().clone(),
                    width: *width,
                    height: *height,
                    clear_color: *clear_color,
                }),
                RenderPacket::UploadBuffer { data, .. } => uploads.push(data.to_vec()),
                RenderPacket::DrawQuad { vertex_count, .. } => draws.push(*vertex_count),
                RenderPacket::Present(p) => presents.push(PresentSignature {
                    target_backing: backings.get(&p.target).unwrap().clone(),
                    guest_rect: p.guest_rect,
                    transform: p.transform,
                    swapchain_width: p.swapchain_width,
                    swapchain_height: p.swapchain_height,
                    swapchain_format: p.swapchain_format,
                    filter: p.filter,
                }),
                _ => {}
            }
        }
        FrameSignature {
            passes,
            uploads,
            draws,
            presents,
        }
    }

    fn add_map(w: &mut VrTraceWriter, space: AddressSpaceHandle, va: u64, pa: u64) {
        w.push_record(VrTraceRecord::GmmuMap {
            space,
            gpu_va: GpuVAddr::new(va),
            paddr: GuestPAddr::new(pa),
            len: ByteLen::new(GUEST_PAGE_SIZE),
        })
        .unwrap();
    }

    fn make_layer(space: AddressSpaceHandle, gpu_va: GpuVAddr) -> PresentLayer {
        PresentLayer {
            backing: SurfaceBacking::GpuVirtual {
                address_space: space,
                gpu_va,
            },
            layout: SurfaceMemoryLayout::Linear { stride_bytes: 32 },
            width: 8,
            height: 8,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            },
            transform: PresentTransform::Identity,
        }
    }

    fn test_meta(producer: &str) -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch1,
            title_id: TitleId::new(0x0100_0000_0000_0001),
            trace_revision: 1,
            producer_build: String::from(producer),
            memory_layout: String::from("4gb"),
            effective_policies: String::from("read_trap=exact"),
            surface_width: 8,
            surface_height: 8,
        }
    }

    fn build_stream_mutation_trace() -> VrTraceDocument {
        let sp0 = AddressSpaceHandle::from_raw_parts(5, 3).unwrap();
        let sp1 = AddressSpaceHandle::from_raw_parts(6, 4).unwrap();
        let ch0 = ChannelHandle::from_raw_parts(7, 2).unwrap();
        let ch1 = ChannelHandle::from_raw_parts(8, 5).unwrap();
        let meta = test_meta("orig");
        let vb = encode_quad_vertices_le(&[
            QuadVertex {
                pos_ndc: [-0.5, -0.5],
                color_rgba: [1.0, 0.0, 0.0, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.5, -0.5],
                color_rgba: [0.0, 1.0, 0.0, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.5, 0.5],
                color_rgba: [0.0, 0.0, 1.0, 1.0],
            },
        ]);

        let mut w = VrTraceWriter::new(meta, VrTraceLimits::default()).unwrap();
        for s in [sp0, sp1] {
            w.push_record(VrTraceRecord::AddressSpaceCreate {
                space: s,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            })
            .unwrap();
        }
        add_map(&mut w, sp0, 0x10_0000, 0x1000);
        add_map(&mut w, sp0, 0x20_0000, 0x1_0000);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: ch0,
            address_space: sp0,
        })
        .unwrap();
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: ch1,
            address_space: sp1,
        })
        .unwrap();
        w.push_record(VrTraceRecord::EngineState(Box::new(EngineState {
            channel: ch1,
            subchannel: 0,
            engine_class: SYNTHETIC_ENGINE_CLASS,
            qmd_addr: None,
            regs: Vec::new(),
            macro_ram: Vec::new(),
            macro_positions: Vec::new(),
        })))
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &vb)
            .unwrap();
        w.end_snapshot().unwrap();

        let mut f1 = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        f1.extend_from_slice(&encode_clear_color_words([0.25, 0.5, 0.75, 1.0]));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: ch0,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: f1,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(10),
            layers: vec![make_layer(sp0, GpuVAddr::new(0x20_0000))],
            fences: Vec::new(),
        })
        .unwrap();

        add_map(&mut w, sp1, 0x30_0000, 0x1000);
        add_map(&mut w, sp1, 0x40_0000, 0x2_0000);
        w.push_record(VrTraceRecord::GmmuUnmap {
            space: sp0,
            gpu_va: GpuVAddr::new(0x20_0000),
            len: ByteLen::new(GUEST_PAGE_SIZE),
        })
        .unwrap();
        let mut f2 = encode_set_target_words(GpuVAddr::new(0x40_0000), 8, 8).to_vec();
        f2.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        f2.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x30_0000), 3));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: ch1,
            work_seq: WorkSeq::new(2),
            gpfifo_entries: Vec::new(),
            inline_words: f2,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(20),
            layers: vec![make_layer(sp1, GpuVAddr::new(0x40_0000))],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn record_from_2_round_trips_lz4_and_produces_equivalent_frames() {
        let trace_a = build_synthetic_clear_quad_trace(3, 64, 32).unwrap();
        let cfg = RecordFromConfig {
            from_frame: nz(2),
            producer_build: String::from("rerecord-test"),
        };

        let out_a = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&trace_a, &cfg)
            .unwrap();
        assert_eq!(out_a.frames.len(), 3);
        let trace_b = out_a.recorded_trace.unwrap();
        assert_eq!(trace_b.metadata().producer_build, "rerecord-test");

        let snap_regs = trace_b
            .snapshot_records()
            .iter()
            .find_map(|r| match r {
                VrTraceRecord::EngineState(s) => Some(s.regs.len()),
                _ => None,
            })
            .unwrap();
        assert_eq!(snap_regs, 4);
        assert!(trace_b.snapshot_records().iter().any(|r| matches!(
            r,
            VrTraceRecord::SyncpointSnapshot { syncpoints }
                if syncpoints == &[SyncpointState { id: 0, value: 0 }]
        )));

        let stream_seqs: Vec<_> = trace_b
            .stream_records()
            .iter()
            .filter_map(|r| match r {
                VrTraceRecord::CpuWrite { work_seq, .. }
                | VrTraceRecord::GpuSubmit { work_seq, .. } => Some(("ws", work_seq.get())),
                VrTraceRecord::Present { frame_id, .. } => Some(("fid", frame_id.get())),
                _ => None,
            })
            .collect();
        assert_eq!(
            stream_seqs,
            vec![
                ("ws", 1),
                ("ws", 1),
                ("fid", 1),
                ("ws", 2),
                ("ws", 2),
                ("fid", 2),
            ]
        );

        let limits = VrTraceLimits::default();
        let wire_b = encode_trace(&trace_b, VrTraceCodec::Lz4Chunks, &limits).unwrap();
        let decoded_b = decode_trace(&wire_b, &limits).unwrap();
        assert_eq!(decoded_b, trace_b);

        let out_b = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&decoded_b)
            .unwrap();
        assert_eq!(out_b.frames.len(), 2);
        assert_eq!(out_b.frames[0].frame_id, FrameId::new(1));
        assert_eq!(out_b.frames[1].frame_id, FrameId::new(2));
        assert_eq!(
            frame_signature(&out_b.frames[0], &out_b.image_backings),
            frame_signature(&out_a.frames[1], &out_a.image_backings)
        );
        assert_eq!(
            frame_signature(&out_b.frames[1], &out_b.image_backings),
            frame_signature(&out_a.frames[2], &out_a.image_backings)
        );
    }

    #[test]
    fn record_from_1_and_out_of_range_guards_behave_strictly() {
        let trace_a = build_synthetic_clear_quad_trace(2, 32, 16).unwrap();

        let cfg1 = RecordFromConfig {
            from_frame: nz(1),
            producer_build: String::from("from-1"),
        };
        let out_a = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&trace_a, &cfg1)
            .unwrap();
        let trace_b = out_a.recorded_trace.unwrap();
        let out_b = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&trace_b)
            .unwrap();
        assert_eq!(out_b.frames.len(), 2);
        assert_eq!(
            frame_signature(&out_b.frames[0], &out_b.image_backings),
            frame_signature(&out_a.frames[0], &out_a.image_backings)
        );
        assert_eq!(
            frame_signature(&out_b.frames[1], &out_b.image_backings),
            frame_signature(&out_a.frames[1], &out_a.image_backings)
        );

        let cfg2 = RecordFromConfig {
            from_frame: nz(2),
            producer_build: String::from("from-2"),
        };
        assert!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_from(&trace_a, &cfg2)
                .is_ok()
        );
        let cfg3 = RecordFromConfig {
            from_frame: nz(3),
            producer_build: String::from("oob"),
        };
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_from(&trace_a, &cfg3),
            Err(PipelineError::RecordFromOutOfRange(3, 2))
        );

        let meta = VrTraceMetadata {
            platform: Platform::Switch1,
            title_id: TitleId::new(0x0100_0000_0000_0001),
            trace_revision: 1,
            producer_build: String::from("empty"),
            memory_layout: String::from("4gb"),
            effective_policies: String::from("read_trap=exact"),
            surface_width: 8,
            surface_height: 8,
        };
        let mut w = VrTraceWriter::new(meta, VrTraceLimits::default()).unwrap();
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x1000),
            work_seq: WorkSeq::new(1),
            bytes: vec![1, 2, 3, 4],
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let zero_frame = w.finish().unwrap();
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_from(&zero_frame, &cfg1),
            Err(PipelineError::RecordFromOutOfRange(1, 0))
        );
    }

    #[test]
    fn record_from_translates_non_zero_handles_and_stream_space_channel_mutations() {
        let doc = build_stream_mutation_trace();
        let cfg = RecordFromConfig {
            from_frame: nz(2),
            producer_build: String::from("stream-mut"),
        };
        let out_a = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&doc, &cfg)
            .unwrap();
        let rec_b = out_a.recorded_trace.unwrap();

        // Confirm local handle translation in snapshot (not trace handle index 5 / gen 3).
        let snap_sp = rec_b
            .snapshot_records()
            .iter()
            .find_map(|r| match r {
                VrTraceRecord::AddressSpaceCreate { space, .. } => Some(*space),
                _ => None,
            })
            .unwrap();
        assert_eq!(snap_sp, AddressSpaceHandle::from_raw_parts(0, 1).unwrap());

        let out_b = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&rec_b)
            .unwrap();
        assert_eq!(out_b.frames.len(), 1);
        assert_eq!(
            frame_signature(&out_b.frames[0], &out_b.image_backings),
            frame_signature(&out_a.frames[1], &out_a.image_backings)
        );

        // [D1] forward_record accepts End as no-op and fails closed on non-stream/unsupported records.
        let mut sess = TraceReplaySession::new(ReplayLimits::default()).unwrap();
        let mut rec = TraceRecorder::open(&test_meta("d1"), &cfg, &mut sess, 1).unwrap();
        assert_eq!(
            rec.forward_record(&VrTraceRecord::End, &mut sess, 1),
            Ok(())
        );
        let bad = VrTraceRecord::ChannelResume {
            channel: ChannelHandle::from_raw_parts(0, 1).unwrap(),
            work_seq: WorkSeq::new(1),
        };
        assert_eq!(
            rec.forward_record(&bad, &mut sess, 1),
            Err(PipelineError::UnsupportedRecord(
                "unsupported record in trace recorder"
            ))
        );
    }

    #[derive(Clone, Copy)]
    enum Frame2Mode {
        PresentOnly,
        DrawWithoutClear,
        ClearOtherThenDrawPreCut,
        ClearAndPresent,
    }

    fn build_two_frame_pre_cut_doc(mode: Frame2Mode) -> VrTraceDocument {
        let sp0 = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let ch0 = ChannelHandle::from_raw_parts(0, 1).unwrap();
        let vb = encode_quad_vertices_le(&[
            QuadVertex {
                pos_ndc: [-0.5, -0.5],
                color_rgba: [1.0, 0.0, 0.0, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.5, -0.5],
                color_rgba: [0.0, 1.0, 0.0, 1.0],
            },
            QuadVertex {
                pos_ndc: [0.5, 0.5],
                color_rgba: [0.0, 0.0, 1.0, 1.0],
            },
        ]);
        let mut w = VrTraceWriter::new(test_meta("pre-cut"), VrTraceLimits::default()).unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: sp0,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        add_map(&mut w, sp0, 0x10_0000, 0x1000);
        add_map(&mut w, sp0, 0x20_0000, 0x1_0000);
        add_map(&mut w, sp0, 0x21_0000, 0x2_0000);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: ch0,
            address_space: sp0,
        })
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &vb)
            .unwrap();
        w.end_snapshot().unwrap();

        let mut f1 = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        f1.extend_from_slice(&encode_clear_color_words([0.2, 0.4, 0.6, 1.0]));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: ch0,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: f1,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![make_layer(sp0, GpuVAddr::new(0x20_0000))],
            fences: Vec::new(),
        })
        .unwrap();

        let (f2_words, f2_present_va) = match mode {
            Frame2Mode::PresentOnly => (None, 0x20_0000_u64),
            Frame2Mode::DrawWithoutClear => {
                // Clear A *after* the pre-cut draw so a buggy handle_draw is not masked by Present(A).
                let mut words = encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3).to_vec();
                words.extend_from_slice(&encode_clear_color_words([0.3, 0.3, 0.3, 1.0]));
                (Some(words), 0x20_0000)
            }
            Frame2Mode::ClearOtherThenDrawPreCut => {
                // Present freshly-cleared B so only handle_draw(A) can reject the pre-cut draw.
                let mut words = encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8).to_vec();
                words.extend_from_slice(&encode_clear_color_words([0.9, 0.1, 0.1, 1.0]));
                words.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8));
                words.extend_from_slice(&encode_draw_quad_words(GpuVAddr::new(0x10_0000), 3));
                (Some(words), 0x21_0000)
            }
            Frame2Mode::ClearAndPresent => (
                Some(encode_clear_color_words([0.5, 0.6, 0.7, 1.0]).to_vec()),
                0x20_0000,
            ),
        };
        if let Some(inline_words) = f2_words {
            w.push_record(VrTraceRecord::GpuSubmit {
                channel: ch0,
                work_seq: WorkSeq::new(2),
                gpfifo_entries: Vec::new(),
                inline_words,
            })
            .unwrap();
        }
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(2),
            layers: vec![make_layer(sp0, GpuVAddr::new(f2_present_va))],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn record_from_rejects_pre_cut_image_reuse_and_allows_recleared_target() {
        let cfg = RecordFromConfig {
            from_frame: nz(2),
            producer_build: String::from("pre-cut-check"),
        };
        let pre_cut_err = Err(PipelineError::UnsupportedRecord(
            "record-from depends on pre-cut rendered image",
        ));

        // 1. Frame 2 re-presents Frame 1 image without clear/draw.
        let present_only = build_two_frame_pre_cut_doc(Frame2Mode::PresentOnly);
        let full_present = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&present_only)
            .unwrap();
        assert_eq!(full_present.frames.len(), 2);
        let targets: Vec<_> = full_present
            .frames
            .iter()
            .map(|f| {
                f.packets
                    .iter()
                    .find_map(|p| match p {
                        RenderPacket::Present(pkt) => Some(pkt.target),
                        _ => None,
                    })
                    .unwrap()
            })
            .collect();
        assert_eq!(targets[0], targets[1]);
        assert_eq!(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_from(&present_only, &cfg),
            pre_cut_err
        );

        // 2. Frame 2 draws into pre-cut image without re-clearing (with and without pending clear on another target).
        for mode in [
            Frame2Mode::DrawWithoutClear,
            Frame2Mode::ClearOtherThenDrawPreCut,
        ] {
            let draw_doc = build_two_frame_pre_cut_doc(mode);
            let full_draw = TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document(&draw_doc)
                .unwrap();
            assert_eq!(full_draw.frames.len(), 2);
            assert_eq!(
                TraceReplaySession::new(ReplayLimits::default())
                    .unwrap()
                    .replay_document_from(&draw_doc, &cfg),
                pre_cut_err
            );
        }

        // 3. Frame 2 clears the image again before presenting -> record-from 2 succeeds and round-trips.
        let recleared = build_two_frame_pre_cut_doc(Frame2Mode::ClearAndPresent);
        let out_a = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&recleared, &cfg)
            .unwrap();
        let trace_b = out_a.recorded_trace.unwrap();
        let out_b = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&trace_b)
            .unwrap();
        assert_eq!(out_b.frames.len(), 1);
        assert_eq!(
            frame_signature(&out_b.frames[0], &out_b.image_backings),
            frame_signature(&out_a.frames[1], &out_a.image_backings)
        );
    }

    fn build_two_target_i4_doc(present_va: u64, crop: SurfaceRect) -> VrTraceDocument {
        let sp0 = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let ch0 = ChannelHandle::from_raw_parts(0, 1).unwrap();
        let mut w = VrTraceWriter::new(test_meta("i4-targets"), VrTraceLimits::default()).unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: sp0,
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        add_map(&mut w, sp0, 0x20_0000, 0x1_0000);
        add_map(&mut w, sp0, 0x21_0000, 0x2_0000);
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: ch0,
            address_space: sp0,
        })
        .unwrap();
        w.end_snapshot().unwrap();

        // Frame 1 (pre-cut): initializes target A (0x1_0000 -> handle 0), then B (0x2_0000 -> handle 1).
        let mut f1 = encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8).to_vec();
        f1.extend_from_slice(&encode_clear_color_words([0.1, 0.2, 0.3, 1.0]));
        f1.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8));
        f1.extend_from_slice(&encode_clear_color_words([0.4, 0.5, 0.6, 1.0]));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: ch0,
            work_seq: WorkSeq::new(1),
            gpfifo_entries: Vec::new(),
            inline_words: f1,
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![make_layer(sp0, GpuVAddr::new(0x20_0000))],
            fences: Vec::new(),
        })
        .unwrap();

        // Frame 2 (post-cut): clears B first, then A -> in recorded trace B handles swap (B=0, A=1).
        let mut f2 = encode_set_target_words(GpuVAddr::new(0x21_0000), 8, 8).to_vec();
        f2.extend_from_slice(&encode_clear_color_words([1.0, 0.0, 0.0, 1.0]));
        f2.extend_from_slice(&encode_set_target_words(GpuVAddr::new(0x20_0000), 8, 8));
        f2.extend_from_slice(&encode_clear_color_words([0.0, 0.0, 1.0, 1.0]));
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: ch0,
            work_seq: WorkSeq::new(2),
            gpfifo_entries: Vec::new(),
            inline_words: f2,
        })
        .unwrap();
        let mut layer = make_layer(sp0, GpuVAddr::new(present_va));
        layer.crop = crop;
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(2),
            layers: vec![layer],
            fences: Vec::new(),
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        w.finish().unwrap()
    }

    #[test]
    fn i4_frame_signature_tracks_canonical_target_across_pre_cut_handles_and_rejects_inversion() {
        let crop_a = SurfaceRect {
            x: 1,
            y: 2,
            width: 5,
            height: 4,
        };
        let crop_b = SurfaceRect {
            x: 0,
            y: 0,
            width: 8,
            height: 8,
        };
        let cfg = RecordFromConfig {
            from_frame: nz(2),
            producer_build: String::from("i4-cut"),
        };

        let doc_a = build_two_target_i4_doc(0x20_0000, crop_a);
        let out_a = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&doc_a, &cfg)
            .unwrap();
        let rec_b = out_a.recorded_trace.as_ref().unwrap();
        let out_b = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(rec_b)
            .unwrap();

        let presented_handle = |frame: &ReplayFramePackets| {
            frame
                .packets
                .iter()
                .find_map(|p| match p {
                    RenderPacket::Present(pkt) => Some(pkt.target),
                    _ => None,
                })
                .unwrap()
        };
        // Pre-cut target A has different local ImageHandle in A vs B, yet canonical signature matches.
        assert_ne!(
            presented_handle(&out_a.frames[1]),
            presented_handle(&out_b.frames[0])
        );
        let sig_a = frame_signature(&out_a.frames[1], &out_a.image_backings);
        let sig_b = frame_signature(&out_b.frames[0], &out_b.image_backings);
        assert_eq!(sig_a, sig_b);

        // Presenting the other rendered target (B instead of A) with identical passes must fail signature.
        let out_inverted = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&build_two_target_i4_doc(0x21_0000, crop_a))
            .unwrap();
        assert_ne!(
            sig_a,
            frame_signature(&out_inverted.frames[1], &out_inverted.image_backings)
        );

        // Changing crop or present filter must also fail signature.
        let out_diff_crop = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&build_two_target_i4_doc(0x20_0000, crop_b))
            .unwrap();
        assert_ne!(
            sig_a,
            frame_signature(&out_diff_crop.frames[1], &out_diff_crop.image_backings)
        );
        let out_nearest = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .with_present_filter(PresentFilterMode::Nearest)
            .replay_document(rec_b)
            .unwrap();
        assert_ne!(
            sig_a,
            frame_signature(&out_nearest.frames[0], &out_nearest.image_backings)
        );
    }

    #[test]
    fn c9_record_from_budget_enforces_exact_cap() {
        let doc = build_synthetic_clear_quad_trace(3, 32, 32).unwrap();
        let cfg = RecordFromConfig {
            from_frame: nz(2),
            producer_build: String::from("c9-cut"),
        };
        let full = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document_from(&doc, &cfg)
            .unwrap();
        let exact_bytes = usize::try_from(full.materialized_bytes).unwrap();
        let no_rec = TraceReplaySession::new(ReplayLimits::default())
            .unwrap()
            .replay_document(&doc)
            .unwrap();
        // Recording adds snapshot + forwarded stream materialization bytes over plain replay.
        assert!(full.materialized_bytes > no_rec.materialized_bytes);

        // Exact limit succeeds cleanly; exact limit - 1 fails closed with MaterializationLimitExceeded.
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_materialized_bytes: exact_bytes,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document_from(&doc, &cfg)
            .unwrap()
            .materialized_bytes,
            full.materialized_bytes
        );
        assert_eq!(
            TraceReplaySession::new(ReplayLimits {
                max_total_materialized_bytes: exact_bytes - 1,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document_from(&doc, &cfg),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: full.materialized_bytes,
                limit: full.materialized_bytes - 1,
                frame_ordinal: 3,
            })
        );
        // Tight cap that fits frame 1 replay but not the frame-2 snapshot cut rejects at frame 2.
        let frame1_only = usize::try_from(
            TraceReplaySession::new(ReplayLimits::default())
                .unwrap()
                .replay_document_prefix(&doc, Some(nz(1)))
                .unwrap()
                .materialized_bytes,
        )
        .unwrap();
        assert!(matches!(
            TraceReplaySession::new(ReplayLimits {
                max_total_materialized_bytes: frame1_only + 64,
                ..ReplayLimits::default()
            })
            .unwrap()
            .replay_document_from(&doc, &cfg),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                frame_ordinal: 2,
                ..
            })
        ));
    }

    #[test]
    fn c9_trace_record_materialized_bytes_sizes_every_record_variant() {
        use super::trace_record_materialized_bytes;
        use crate::vrtrace::{MacroPosition, RegWrite};
        use viberden_types::{DepKind, DepTicket};

        let base = u64::try_from(size_of::<VrTraceRecord>()).unwrap();
        let sp0 = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let ch0 = ChannelHandle::from_raw_parts(0, 1).unwrap();
        let eng = VrTraceRecord::EngineState(Box::new(EngineState {
            channel: ch0,
            subchannel: 0,
            engine_class: SYNTHETIC_ENGINE_CLASS,
            qmd_addr: None,
            regs: vec![RegWrite {
                offset: 0,
                value: 1,
            }],
            macro_ram: vec![0xAA, 0xBB],
            macro_positions: vec![MacroPosition {
                index: 0,
                start_word: 0,
            }],
        }));
        assert_eq!(
            trace_record_materialized_bytes(&eng),
            Some(
                base + u64::try_from(
                    size_of::<EngineState>()
                        + size_of::<RegWrite>()
                        + 2 * size_of::<u32>()
                        + size_of::<MacroPosition>()
                )
                .unwrap()
            )
        );
        assert_eq!(
            trace_record_materialized_bytes(&VrTraceRecord::MemoryBlob {
                hash: crate::vrtrace::Xxh3Hash128::of(b"abc"),
                data: vec![1, 2, 3],
            }),
            Some(base + 3)
        );
        assert_eq!(
            trace_record_materialized_bytes(&VrTraceRecord::SyncpointSnapshot {
                syncpoints: vec![SyncpointState { id: 1, value: 2 }],
            }),
            Some(base + u64::try_from(size_of::<SyncpointState>()).unwrap())
        );
        assert_eq!(
            trace_record_materialized_bytes(&VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::new(0x1000),
                work_seq: WorkSeq::new(1),
                bytes: vec![0_u8; 17],
            }),
            Some(base + 17)
        );
        assert_eq!(
            trace_record_materialized_bytes(&VrTraceRecord::GpuSubmit {
                channel: ch0,
                work_seq: WorkSeq::new(1),
                gpfifo_entries: vec![1, 2],
                inline_words: vec![3, 4, 5],
            }),
            Some(base + 2 * 8 + 3 * 4)
        );
        assert_eq!(
            trace_record_materialized_bytes(&VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![make_layer(sp0, GpuVAddr::new(0x20_0000))],
                fences: vec![DepTicket {
                    kind: DepKind::Syncpoint,
                    id: 0,
                    value: 1,
                }],
            }),
            Some(base + u64::try_from(size_of::<PresentLayer>() + size_of::<DepTicket>()).unwrap())
        );
        assert_eq!(
            trace_record_materialized_bytes(&VrTraceRecord::End),
            Some(base)
        );
    }
}
