//! Pure `--record-from K` fresh-snapshot capture and stream re-recording (`docs/architecture.md`).

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use viberden_types::{ByteLen, FrameId, GpuVAddr, SpanSegment, WorkSeq};

use super::TraceReplaySession;
use crate::pipeline::PipelineError as E;
use crate::synthetic::SYNTHETIC_ENGINE_CLASS;
use crate::vrtrace::{
    AddressSpaceKind, EngineState, SurfaceBacking, SyncpointState, VrTraceDocument, VrTraceLimits,
    VrTraceMetadata, VrTraceRecord, VrTraceWriter,
};

/// Configuration for `--record-from K` pure trace re-recording (`from_frame` is 1-based ordinal).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordFromConfig {
    pub from_frame: NonZeroU64,
    pub producer_build: String,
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
        sess: &TraceReplaySession,
    ) -> Result<Self, E> {
        use VrTraceRecord as R;
        let meta = VrTraceMetadata {
            producer_build: cfg.producer_build.clone(),
            ..orig_meta.clone()
        };
        let mut writer = VrTraceWriter::new(meta, VrTraceLimits::default())?;

        for &space in &sess.st.space_order {
            let gmmu = sess.gmmu(space)?;
            writer.push_record(R::AddressSpaceCreate {
                space,
                kind: AddressSpaceKind::Gmmu,
                address_bits: gmmu.address_bits(),
            })?;
            let iter = gmmu
                .translate_span(GpuVAddr::ZERO, ByteLen::new(gmmu.address_limit()))
                .map_err(|_| E::ResourceError("snapshot translate_span failed"))?;
            let mut cursor = 0_u64;
            for seg in iter {
                let len = seg.len();
                if let SpanSegment::Mapped { paddr, .. } = seg {
                    let gpu_va = GpuVAddr::new(cursor);
                    writer.push_record(R::GmmuMap {
                        space,
                        gpu_va,
                        paddr,
                        len,
                    })?;
                }
                cursor = cursor.saturating_add(len.get());
            }
        }

        for &channel in &sess.st.channel_order {
            let ch = sess
                .channels
                .get(channel)
                .map_err(|_| E::ResourceError("unknown channel"))?;
            let address_space = ch.local_space;
            writer.push_record(R::ChannelCreate {
                channel,
                address_space,
            })?;
            writer.push_record(R::EngineState(Box::new(EngineState {
                channel,
                subchannel: 0,
                engine_class: SYNTHETIC_ENGINE_CLASS,
                qmd_addr: None,
                regs: ch.decoder.export_regs(),
                macro_ram: Vec::new(),
                macro_positions: Vec::new(),
            })))?;
        }

        if !sess.st.syncpoints.is_empty() {
            let syncpoints = sess
                .st
                .syncpoints
                .iter()
                .map(|(&id, &value)| SyncpointState { id, value })
                .collect();
            writer.push_record(R::SyncpointSnapshot { syncpoints })?;
        }

        sess.ram.export_to_writer(&mut writer)?;
        writer.end_snapshot()?;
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

    /// Translates and records one stream record with local handles and dense `WorkSeq`/`FrameId`.
    pub(super) fn forward_record(
        &mut self,
        rec: &VrTraceRecord,
        sess: &TraceReplaySession,
    ) -> Result<(), E> {
        use VrTraceRecord as R;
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
            R::End => return Ok(()),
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
        self.writer.push_record(out)?;
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<VrTraceDocument, E> {
        self.writer.push_record(VrTraceRecord::End)?;
        Ok(self.writer.finish()?)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, FrameId, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr,
        Platform, TitleId, WorkSeq,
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

    type FrameSignature = (Vec<Option<[f32; 4]>>, Vec<Vec<u8>>, Vec<u32>);

    fn nz(v: u64) -> NonZeroU64 {
        NonZeroU64::new(v).unwrap()
    }

    /// Extracts observable rendering semantics (clears, uploads, draw counts) independent of
    /// local handle numbers and `frame_id` numbering so trace `A[K..]` and trace `B` compare cleanly.
    fn frame_signature(frame: &ReplayFramePackets) -> FrameSignature {
        let mut clears = Vec::new();
        let mut uploads = Vec::new();
        let mut draws = Vec::new();
        for pkt in &frame.packets {
            match pkt {
                RenderPacket::BeginRenderPass { clear_color, .. } => clears.push(*clear_color),
                RenderPacket::UploadBuffer { data, .. } => uploads.push(data.to_vec()),
                RenderPacket::DrawQuad { vertex_count, .. } => draws.push(*vertex_count),
                _ => {}
            }
        }
        (clears, uploads, draws)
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
            frame_signature(&out_b.frames[0]),
            frame_signature(&out_a.frames[1])
        );
        assert_eq!(
            frame_signature(&out_b.frames[1]),
            frame_signature(&out_a.frames[2])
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
            frame_signature(&out_b.frames[0]),
            frame_signature(&out_a.frames[0])
        );
        assert_eq!(
            frame_signature(&out_b.frames[1]),
            frame_signature(&out_a.frames[1])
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
            frame_signature(&out_b.frames[0]),
            frame_signature(&out_a.frames[1])
        );

        // [D1] forward_record accepts End as no-op and fails closed on non-stream/unsupported records.
        let sess = TraceReplaySession::new(ReplayLimits::default()).unwrap();
        let mut rec = TraceRecorder::open(&test_meta("d1"), &cfg, &sess).unwrap();
        assert_eq!(rec.forward_record(&VrTraceRecord::End, &sess), Ok(()));
        let bad = VrTraceRecord::ChannelResume {
            channel: ChannelHandle::from_raw_parts(0, 1).unwrap(),
            work_seq: WorkSeq::new(1),
        };
        assert_eq!(
            rec.forward_record(&bad, &sess),
            Err(PipelineError::UnsupportedRecord(
                "unsupported record in trace recorder"
            ))
        );
    }
}
