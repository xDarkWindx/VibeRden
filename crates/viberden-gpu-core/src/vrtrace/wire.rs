//! `.vrtrace` v1 container framing, `Lz4Chunks` compression, and `XXH3-128` stream verification.

use std::borrow::Cow;

use super::json::{decode_metadata, encode_metadata};
use super::records::{
    Reader, check_u32_cap, check_u64_cap, decode_record_exact, encode_record, put_u16, put_u32,
    put_u64,
};
use super::types::{
    DEFAULT_LZ4_CHUNK_BYTES, VRTRACE_FORMAT_VERSION, VRTRACE_MAGIC, VrTraceCodec,
    VrTraceError as E, VrTraceLimits, Xxh3Hash128,
};
use super::validator::limit_err;
use super::{VrTraceDocument, VrTraceWriter};

/// Encodes a validated [`VrTraceDocument`] into `.vrtrace` v1 wire bytes using `codec` and `limits`.
///
/// Re-validates `limits`, header metadata, and container/wire caps (`max_metadata_bytes`,
/// `max_records`, `max_record_payload_bytes`, `max_uncompressed_bytes`, `max_lz4_chunk_bytes`).
pub fn encode_trace(
    doc: &VrTraceDocument,
    codec: VrTraceCodec,
    limits: &VrTraceLimits,
) -> Result<Vec<u8>, E> {
    limits.validate()?;
    let meta = encode_metadata(doc.metadata())?;
    let meta_len = check_u32_cap("max_metadata_bytes", meta.len(), limits.max_metadata_bytes)?;
    if doc.records().len() > limits.max_records {
        return Err(limit_err(
            "max_records",
            doc.records().len(),
            limits.max_records,
        ));
    }

    let mut uncompressed = Vec::new();
    let mut payload = Vec::new();
    for rec in doc.records() {
        payload.clear();
        let tag = encode_record(rec, &mut payload)?;
        let plen = check_u32_cap(
            "max_record_payload_bytes",
            payload.len(),
            limits.max_record_payload_bytes,
        )?;
        let projected = u64::try_from(uncompressed.len())
            .unwrap_or(u64::MAX)
            .saturating_add(6)
            .saturating_add(u64::from(plen));
        check_u64_cap(
            "max_uncompressed_bytes",
            projected,
            limits.max_uncompressed_bytes,
        )?;
        put_u16(&mut uncompressed, tag);
        put_u32(&mut uncompressed, plen);
        uncompressed.extend_from_slice(&payload);
    }

    let stream_hash = Xxh3Hash128::of(&uncompressed);
    let uncomp_len = u64::try_from(uncompressed.len()).unwrap_or(u64::MAX);
    let compressed = match codec {
        VrTraceCodec::Uncompressed => uncompressed,
        VrTraceCodec::Lz4Chunks => compress_lz4_chunks(&uncompressed, limits.max_lz4_chunk_bytes)?,
    };
    let comp_len = u64::try_from(compressed.len()).unwrap_or(u64::MAX);

    let cap = 52_usize
        .saturating_add(meta.len())
        .saturating_add(compressed.len());
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&VRTRACE_MAGIC);
    put_u32(&mut out, VRTRACE_FORMAT_VERSION);
    out.push(codec as u8);
    out.extend_from_slice(&[0_u8; 3]);
    put_u32(&mut out, meta_len);
    out.extend_from_slice(&meta);
    put_u64(&mut out, uncomp_len);
    put_u64(&mut out, comp_len);
    out.extend_from_slice(stream_hash.as_bytes());
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Decodes and validates a `.vrtrace` v1 byte stream strictly enforcing fail-closed `limits`.
pub fn decode_trace(bytes: &[u8], limits: &VrTraceLimits) -> Result<VrTraceDocument, E> {
    limits.validate()?;
    let mut r = Reader::new(bytes);
    if r.take(8, "header magic")? != VRTRACE_MAGIC {
        return Err(E::InvalidHeader("bad magic"));
    }
    if r.u32("header version")? != VRTRACE_FORMAT_VERSION {
        return Err(E::InvalidHeader("unsupported format_version"));
    }
    let codec = match r.u8("header codec")? {
        0 => VrTraceCodec::Uncompressed,
        1 => VrTraceCodec::Lz4Chunks,
        _ => return Err(E::InvalidHeader("unknown codec")),
    };
    if r.take(3, "header reserved")? != [0, 0, 0] {
        return Err(E::InvalidHeader("non-zero reserved bytes"));
    }

    let meta_len = r.u32("metadata_len")?;
    if meta_len == 0 {
        return Err(E::InvalidHeader("zero metadata_len"));
    }
    check_u64_cap(
        "max_metadata_bytes",
        u64::from(meta_len),
        u64::from(limits.max_metadata_bytes),
    )?;
    let meta_bytes = r.take(usize::try_from(meta_len).unwrap_or(usize::MAX), "metadata")?;
    let metadata = decode_metadata(meta_bytes)?;

    let uncomp_len = r.u64("uncompressed_len")?;
    let comp_len = r.u64("compressed_len")?;
    let expected_hash = Xxh3Hash128::from_bytes(r.array::<16>("stream_xxh3_128")?);

    let rem_u64 = u64::try_from(r.remaining()).unwrap_or(u64::MAX);
    if comp_len > rem_u64 {
        return Err(E::UnexpectedEof("stream payload"));
    }
    if comp_len < rem_u64 {
        return Err(E::TrailingBytes("post-envelope"));
    }
    check_u64_cap(
        "max_uncompressed_bytes",
        uncomp_len,
        limits.max_uncompressed_bytes,
    )?;
    let payload = r.take(r.remaining(), "stream payload")?;

    let uncompressed: Cow<'_, [u8]> = match codec {
        VrTraceCodec::Uncompressed => {
            if comp_len != uncomp_len {
                return Err(E::CompressionError("uncompressed length mismatch"));
            }
            Cow::Borrowed(payload)
        }
        VrTraceCodec::Lz4Chunks => Cow::Owned(decompress_lz4_chunks(
            payload,
            uncomp_len,
            limits.max_lz4_chunk_bytes,
        )?),
    };
    if Xxh3Hash128::of(&uncompressed) != expected_hash {
        return Err(E::ChecksumMismatch);
    }

    let mut writer = VrTraceWriter::new(metadata, *limits)?;
    let mut sr = Reader::new(&uncompressed);
    let mut count: usize = 0;
    while sr.remaining() > 0 {
        if count >= limits.max_records {
            return Err(limit_err(
                "max_records",
                count.saturating_add(1),
                limits.max_records,
            ));
        }
        let tag = sr.u16("record tag")?;
        let plen = sr.u32("record payload_len")?;
        check_u64_cap(
            "max_record_payload_bytes",
            u64::from(plen),
            u64::from(limits.max_record_payload_bytes),
        )?;
        let pbytes = sr.take(
            usize::try_from(plen).unwrap_or(usize::MAX),
            "record payload",
        )?;
        let rec = decode_record_exact(tag, pbytes, limits)?;
        writer.push_record(rec)?;
        count = count.saturating_add(1);
    }
    writer.finish()
}

fn compress_lz4_chunks(uncompressed: &[u8], max_chunk: u32) -> Result<Vec<u8>, E> {
    let cap = usize::try_from(DEFAULT_LZ4_CHUNK_BYTES.min(max_chunk)).unwrap_or(usize::MAX);
    let mut out = Vec::new();
    for chunk in uncompressed.chunks(cap) {
        let comp = lz4_flex::block::compress(chunk);
        let ulen = u32::try_from(chunk.len()).map_err(|_| E::CompressionError("chunk > u32"))?;
        let clen = u32::try_from(comp.len()).map_err(|_| E::CompressionError("comp > u32"))?;
        put_u32(&mut out, ulen);
        put_u32(&mut out, clen);
        out.extend_from_slice(&comp);
    }
    Ok(out)
}

fn decompress_lz4_chunks(comp: &[u8], uncomp_len: u64, max_chunk: u32) -> Result<Vec<u8>, E> {
    let mut r = Reader::new(comp);
    let mut out = Vec::new();
    let mut total: u64 = 0;
    while r.remaining() > 0 {
        let ulen = r.u32("lz4 chunk_uncompressed_len")?;
        let clen = r.u32("lz4 chunk_compressed_len")?;
        if ulen == 0 || clen == 0 {
            return Err(E::CompressionError("zero lz4 chunk length"));
        }
        check_u64_cap("max_lz4_chunk_bytes", u64::from(ulen), u64::from(max_chunk))?;
        let chunk_bytes = r.take(usize::try_from(clen).unwrap_or(usize::MAX), "lz4 chunk")?;
        let next_total = total
            .checked_add(u64::from(ulen))
            .filter(|&t| t <= uncomp_len)
            .ok_or(E::CompressionError("lz4 chunk exceeds uncompressed_len"))?;
        let target = usize::try_from(ulen).map_err(|_| E::CompressionError("chunk > usize"))?;
        let mut dec = vec![0_u8; target];
        let written = lz4_flex::block::decompress_into(chunk_bytes, &mut dec)
            .map_err(|_| E::CompressionError("lz4 decompress failed"))?;
        if written != target {
            return Err(E::CompressionError("lz4 short decode"));
        }
        out.extend_from_slice(&dec);
        total = next_total;
    }
    if total != uncomp_len {
        return Err(E::CompressionError("lz4 total uncompressed mismatch"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, DepKind, DepTicket, DeviceAddr, FrameId,
        GpuVAddr, GuestPAddr, Platform, TitleId, WorkSeq,
    };

    use super::{decode_trace, encode_trace};
    use crate::vrtrace::json::encode_metadata;
    use crate::vrtrace::records::{put_u16, put_u32, put_u64};
    use crate::vrtrace::{
        AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MacroPosition, PixelFormat,
        PresentLayer, PresentTransform, RegWrite, SurfaceBacking, SurfaceMemoryLayout, SurfaceRect,
        SyncpointState, VRTRACE_FORMAT_VERSION, VRTRACE_MAGIC, VrTraceCodec, VrTraceDocument,
        VrTraceError, VrTraceLimits, VrTraceMetadata, VrTraceRecord, VrTraceWriter, Xxh3Hash128,
    };

    fn sample_meta() -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch2,
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            trace_revision: 2,
            producer_build: String::from("0.1.0+317840f"),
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

    fn build_full_doc() -> VrTraceDocument {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(0),
            kind: AddressSpaceKind::Gmmu,
            address_bits: 40,
        })
        .unwrap();
        w.push_record(VrTraceRecord::AddressSpaceCreate {
            space: h_space(1),
            kind: AddressSpaceKind::Smmu,
            address_bits: 32,
        })
        .unwrap();
        w.push_record(VrTraceRecord::GmmuMap {
            space: h_space(0),
            gpu_va: GpuVAddr::new(0x10000),
            paddr: GuestPAddr::new(0x20000),
            len: ByteLen::new(0x4000),
        })
        .unwrap();
        w.push_record(VrTraceRecord::SmmuMap {
            space: h_space(1),
            device_va: DeviceAddr::new(0x10000),
            paddr: GuestPAddr::new(0x30000),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
        w.push_record(VrTraceRecord::ChannelCreate {
            channel: h_chan(0),
            address_space: h_space(0),
        })
        .unwrap();
        w.push_record(VrTraceRecord::EngineState(Box::new(EngineState {
            channel: h_chan(0),
            subchannel: 0,
            engine_class: 0xB197,
            qmd_addr: Some(GpuVAddr::new(0x10000)),
            regs: vec![RegWrite {
                offset: 0x40,
                value: 0x55,
            }],
            macro_ram: vec![0x1111_2222],
            macro_positions: vec![MacroPosition {
                index: 0,
                start_word: 0,
            }],
        })))
        .unwrap();
        w.push_snapshot_memory(GuestPAddr::new(0x20000), &[0xAB_u8; 4096])
            .unwrap();
        w.push_record(VrTraceRecord::SyncpointSnapshot {
            syncpoints: vec![SyncpointState { id: 1, value: 42 }],
        })
        .unwrap();
        w.push_record(VrTraceRecord::SemaphoreRegionChange {
            space: h_space(0),
            gpu_va: GpuVAddr::new(0x10004),
            len: ByteLen::new(4),
            enabled: true,
        })
        .unwrap();
        w.end_snapshot().unwrap();
        append_stream_records(&mut w);
        w.finish().unwrap()
    }

    fn append_stream_records(w: &mut VrTraceWriter) {
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x20000),
            work_seq: WorkSeq::new(1),
            bytes: vec![1, 2, 3, 4],
        })
        .unwrap();
        w.push_record(VrTraceRecord::GpuSubmit {
            channel: h_chan(0),
            work_seq: WorkSeq::new(1),
            gpfifo_entries: vec![0x10000],
            inline_words: vec![0x2000_0001],
        })
        .unwrap();
        w.push_record(VrTraceRecord::GmmuUnmap {
            space: h_space(0),
            gpu_va: GpuVAddr::new(0x10000),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
        w.push_record(VrTraceRecord::SmmuUnmap {
            space: h_space(1),
            device_va: DeviceAddr::new(0x10000),
            len: ByteLen::new(0x1000),
        })
        .unwrap();
        w.push_record(VrTraceRecord::SemaphoreRegionChange {
            space: h_space(0),
            gpu_va: GpuVAddr::new(0x10004),
            len: ByteLen::new(4),
            enabled: false,
        })
        .unwrap();
        w.push_record(VrTraceRecord::ChannelResume {
            channel: h_chan(0),
            work_seq: WorkSeq::new(2),
        })
        .unwrap();
        w.push_record(VrTraceRecord::Present {
            frame_id: FrameId::new(1),
            layers: vec![PresentLayer {
                backing: SurfaceBacking::GpuVirtual {
                    address_space: h_space(0),
                    gpu_va: GpuVAddr::new(0x11000),
                },
                layout: SurfaceMemoryLayout::TegraBlockLinear {
                    block_height_log2: 4,
                    block_depth_log2: 0,
                },
                width: 64,
                height: 32,
                format: PixelFormat::Rgba8Unorm,
                crop: SurfaceRect {
                    x: 0,
                    y: 0,
                    width: 64,
                    height: 32,
                },
                transform: PresentTransform::Identity,
            }],
            fences: vec![DepTicket {
                kind: DepKind::Syncpoint,
                id: 1,
                value: 43,
            }],
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
    }

    fn build_raw_container(
        codec: u8,
        uncomp_len: u64,
        comp_payload: &[u8],
        hash: Xxh3Hash128,
    ) -> Vec<u8> {
        let meta = encode_metadata(&sample_meta()).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&VRTRACE_MAGIC);
        put_u32(&mut out, VRTRACE_FORMAT_VERSION);
        out.push(codec);
        out.extend_from_slice(&[0_u8; 3]);
        put_u32(&mut out, u32::try_from(meta.len()).unwrap());
        out.extend_from_slice(&meta);
        put_u64(&mut out, uncomp_len);
        put_u64(&mut out, u64::try_from(comp_payload.len()).unwrap());
        out.extend_from_slice(hash.as_bytes());
        out.extend_from_slice(comp_payload);
        out
    }

    #[test]
    fn round_trip_uncompressed_and_multi_chunk_lz4_preserves_document_and_partitions() {
        let doc = build_full_doc();
        let limits = VrTraceLimits::default();

        let raw = encode_trace(&doc, VrTraceCodec::Uncompressed, &limits).unwrap();
        assert_eq!(&raw[0..8], &VRTRACE_MAGIC);
        assert_eq!(raw[12], 0);
        let dec_raw = decode_trace(&raw, &limits).unwrap();
        assert_eq!(dec_raw, doc);
        assert_eq!(dec_raw.snapshot_records(), doc.snapshot_records());
        assert_eq!(dec_raw.stream_records(), doc.stream_records());
        assert_eq!(
            dec_raw
                .materialize_snapshot_memory(GuestPAddr::new(0x20000), ByteLen::new(4096), 8192)
                .unwrap(),
            vec![0xAB_u8; 4096]
        );

        // Multi-chunk Lz4Chunks with small chunk cap (64 B).
        let small_chunk_lim = VrTraceLimits {
            max_lz4_chunk_bytes: 64,
            ..VrTraceLimits::default()
        };
        let lz4 = encode_trace(&doc, VrTraceCodec::Lz4Chunks, &small_chunk_lim).unwrap();
        assert_eq!(lz4[12], 1);
        assert_eq!(decode_trace(&lz4, &small_chunk_lim).unwrap(), doc);

        // Verify DEFAULT_LZ4_CHUNK_BYTES (256 KiB) cap even when max_lz4_chunk_bytes is 1 MiB.
        let mut w_big = VrTraceWriter::new(sample_meta(), limits).unwrap();
        w_big.end_snapshot().unwrap();
        w_big
            .push_record(VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::new(0x1000),
                work_seq: WorkSeq::new(1),
                bytes: vec![0x5A; 300 * 1024],
            })
            .unwrap();
        w_big.push_record(VrTraceRecord::End).unwrap();
        let big_doc = w_big.finish().unwrap();
        let big_lz4 = encode_trace(&big_doc, VrTraceCodec::Lz4Chunks, &limits).unwrap();
        let strict_256k = VrTraceLimits {
            max_lz4_chunk_bytes: DEFAULT_LZ4_CHUNK_BYTES,
            ..limits
        };
        assert_eq!(decode_trace(&big_lz4, &strict_256k).unwrap(), big_doc);
    }

    #[test]
    fn encode_trace_enforces_exact_limit_boundaries() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x1000),
            work_seq: WorkSeq::new(1),
            bytes: vec![1, 2, 3, 4],
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let doc = w.finish().unwrap();

        let bad_lim = VrTraceLimits {
            max_metadata_bytes: 0,
            ..VrTraceLimits::default()
        };
        assert_eq!(
            encode_trace(&doc, VrTraceCodec::Uncompressed, &bad_lim),
            Err(VrTraceError::ZeroLimit("max_metadata_bytes"))
        );

        let meta_len = u32::try_from(encode_metadata(doc.metadata()).unwrap().len()).unwrap();
        // Exact metadata len succeeds; -1 fails.
        assert!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_metadata_bytes: meta_len,
                    ..VrTraceLimits::default()
                },
            )
            .is_ok()
        );
        assert_eq!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_metadata_bytes: meta_len - 1,
                    ..VrTraceLimits::default()
                },
            ),
            Err(VrTraceError::LimitExceeded {
                field: "max_metadata_bytes",
                actual: u64::from(meta_len),
                limit: u64::from(meta_len - 1),
            })
        );

        // Exact max_records (3) succeeds; 2 fails.
        assert!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_records: 3,
                    ..VrTraceLimits::default()
                },
            )
            .is_ok()
        );
        assert_eq!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_records: 2,
                    ..VrTraceLimits::default()
                },
            ),
            Err(VrTraceError::LimitExceeded {
                field: "max_records",
                actual: 3,
                limit: 2,
            })
        );
    }

    #[test]
    fn encode_trace_enforces_payload_and_uncompressed_boundaries() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::CpuWrite {
            paddr: GuestPAddr::new(0x1000),
            work_seq: WorkSeq::new(1),
            bytes: vec![1, 2, 3, 4],
        })
        .unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let doc = w.finish().unwrap();

        // CpuWrite payload is 8 + 8 + 4 + 4 = 24 B; total uncompressed stream = (6+0) + (6+24) + (6+0) = 42 B.
        assert!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_record_payload_bytes: 24,
                    max_uncompressed_bytes: 42,
                    ..VrTraceLimits::default()
                },
            )
            .is_ok()
        );
        assert_eq!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_record_payload_bytes: 23,
                    ..VrTraceLimits::default()
                },
            ),
            Err(VrTraceError::LimitExceeded {
                field: "max_record_payload_bytes",
                actual: 24,
                limit: 23,
            })
        );
        assert_eq!(
            encode_trace(
                &doc,
                VrTraceCodec::Uncompressed,
                &VrTraceLimits {
                    max_uncompressed_bytes: 41,
                    ..VrTraceLimits::default()
                },
            ),
            Err(VrTraceError::LimitExceeded {
                field: "max_uncompressed_bytes",
                actual: 42,
                limit: 41,
            })
        );
    }

    #[test]
    fn decode_trace_rejects_corrupt_headers_envelope_and_checksum() {
        let lim = VrTraceLimits::default();
        let mut w = VrTraceWriter::new(sample_meta(), lim).unwrap();
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let doc = w.finish().unwrap();
        let valid = encode_trace(&doc, VrTraceCodec::Uncompressed, &lim).unwrap();
        let meta_len = encode_metadata(doc.metadata()).unwrap().len();

        assert_eq!(
            decode_trace(
                &valid,
                &VrTraceLimits {
                    max_records: 0,
                    ..lim
                }
            ),
            Err(VrTraceError::ZeroLimit("max_records"))
        );
        assert_eq!(
            decode_trace(&valid[..7], &lim),
            Err(VrTraceError::UnexpectedEof("header magic"))
        );

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            decode_trace(&bad_magic, &lim),
            Err(VrTraceError::InvalidHeader("bad magic"))
        );

        let mut bad_ver = valid.clone();
        bad_ver[8] = 2;
        assert_eq!(
            decode_trace(&bad_ver, &lim),
            Err(VrTraceError::InvalidHeader("unsupported format_version"))
        );

        let mut bad_codec = valid.clone();
        bad_codec[12] = 2;
        assert_eq!(
            decode_trace(&bad_codec, &lim),
            Err(VrTraceError::InvalidHeader("unknown codec"))
        );

        let mut bad_res = valid.clone();
        bad_res[15] = 1;
        assert_eq!(
            decode_trace(&bad_res, &lim),
            Err(VrTraceError::InvalidHeader("non-zero reserved bytes"))
        );

        let mut zero_meta = valid.clone();
        zero_meta[16..20].copy_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            decode_trace(&zero_meta, &lim),
            Err(VrTraceError::InvalidHeader("zero metadata_len"))
        );

        assert!(matches!(
            decode_trace(
                &valid,
                &VrTraceLimits {
                    max_metadata_bytes: u32::try_from(meta_len - 1).unwrap(),
                    ..lim
                }
            ),
            Err(VrTraceError::LimitExceeded {
                field: "max_metadata_bytes",
                ..
            })
        ));
        assert_eq!(
            decode_trace(&valid[..20 + meta_len - 1], &lim),
            Err(VrTraceError::UnexpectedEof("metadata"))
        );
    }

    #[test]
    fn decode_trace_rejects_corrupt_envelope_lengths_and_checksum() {
        let lim = VrTraceLimits::default();
        let mut w = VrTraceWriter::new(sample_meta(), lim).unwrap();
        w.end_snapshot().unwrap();
        w.push_record(VrTraceRecord::End).unwrap();
        let doc = w.finish().unwrap();
        let valid = encode_trace(&doc, VrTraceCodec::Uncompressed, &lim).unwrap();
        let meta_len = encode_metadata(doc.metadata()).unwrap().len();

        // Truncated stream payload and trailing post-envelope byte.
        assert_eq!(
            decode_trace(&valid[..valid.len() - 1], &lim),
            Err(VrTraceError::UnexpectedEof("stream payload"))
        );
        let mut with_extra = valid.clone();
        with_extra.push(0);
        assert_eq!(
            decode_trace(&with_extra, &lim),
            Err(VrTraceError::TrailingBytes("post-envelope"))
        );

        // max_uncompressed_bytes checked before decompression.
        assert_eq!(
            decode_trace(
                &valid,
                &VrTraceLimits {
                    max_uncompressed_bytes: 11,
                    ..lim
                }
            ),
            Err(VrTraceError::LimitExceeded {
                field: "max_uncompressed_bytes",
                actual: 12,
                limit: 11,
            })
        );

        // Uncompressed comp_len != uncomp_len rejected.
        let mut uncomp_mismatch = valid.clone();
        let env_off = 20 + meta_len;
        uncomp_mismatch[env_off..env_off + 8].copy_from_slice(&11_u64.to_le_bytes());
        assert_eq!(
            decode_trace(&uncomp_mismatch, &lim),
            Err(VrTraceError::CompressionError(
                "uncompressed length mismatch"
            ))
        );

        // Checksum mismatch on hash bit flip.
        let mut bad_hash = valid;
        bad_hash[env_off + 16] ^= 1;
        assert_eq!(
            decode_trace(&bad_hash, &lim),
            Err(VrTraceError::ChecksumMismatch)
        );
    }

    #[test]
    fn decode_trace_rejects_malformed_lz4_chunks_and_short_decode() {
        let lim = VrTraceLimits {
            max_lz4_chunk_bytes: 16,
            ..VrTraceLimits::default()
        };
        let dummy_hash = Xxh3Hash128::of(b"");

        let mk_chunk = |ulen: u32, clen: u32, data: &[u8]| {
            let mut buf = Vec::new();
            put_u32(&mut buf, ulen);
            put_u32(&mut buf, clen);
            buf.extend_from_slice(data);
            buf
        };

        // Zero chunk_uncompressed_len and zero chunk_compressed_len.
        let c_zero_u = build_raw_container(1, 4, &mk_chunk(0, 1, &[0]), dummy_hash);
        assert_eq!(
            decode_trace(&c_zero_u, &lim),
            Err(VrTraceError::CompressionError("zero lz4 chunk length"))
        );
        let c_zero_c = build_raw_container(1, 4, &mk_chunk(4, 0, &[]), dummy_hash);
        assert_eq!(
            decode_trace(&c_zero_c, &lim),
            Err(VrTraceError::CompressionError("zero lz4 chunk length"))
        );

        // chunk_uncompressed_len > max_lz4_chunk_bytes.
        let c_over_cap = build_raw_container(1, 17, &mk_chunk(17, 1, &[0]), dummy_hash);
        assert_eq!(
            decode_trace(&c_over_cap, &lim),
            Err(VrTraceError::LimitExceeded {
                field: "max_lz4_chunk_bytes",
                actual: 17,
                limit: 16,
            })
        );

        // chunk_compressed_len > remaining.
        let c_trunc = build_raw_container(1, 4, &mk_chunk(4, 9, &[0, 0]), dummy_hash);
        assert_eq!(
            decode_trace(&c_trunc, &lim),
            Err(VrTraceError::UnexpectedEof("lz4 chunk"))
        );

        // Chunk exceeds declared uncompressed_len.
        let valid_comp = lz4_flex::block::compress(b"ABCD");
        let c_exceeds = build_raw_container(
            1,
            3,
            &mk_chunk(4, u32::try_from(valid_comp.len()).unwrap(), &valid_comp),
            dummy_hash,
        );
        assert_eq!(
            decode_trace(&c_exceeds, &lim),
            Err(VrTraceError::CompressionError(
                "lz4 chunk exceeds uncompressed_len"
            ))
        );

        // Corrupt LZ4 payload.
        let c_corrupt = build_raw_container(1, 4, &mk_chunk(4, 2, &[0xFF, 0xFF]), dummy_hash);
        assert_eq!(
            decode_trace(&c_corrupt, &lim),
            Err(VrTraceError::CompressionError("lz4 decompress failed"))
        );

        // Short decode: 4 compressed bytes declared as chunk_uncompressed_len = 8.
        let c_short = build_raw_container(
            1,
            8,
            &mk_chunk(8, u32::try_from(valid_comp.len()).unwrap(), &valid_comp),
            dummy_hash,
        );
        assert_eq!(
            decode_trace(&c_short, &lim),
            Err(VrTraceError::CompressionError("lz4 short decode"))
        );

        // LZ4 bomb / over-expansion: 64 KiB zeros compressed into a chunk declaring ulen=4 fails decompress_into.
        let bomb_comp = lz4_flex::block::compress(&vec![0_u8; 64 * 1024]);
        let bomb_lim = VrTraceLimits {
            max_lz4_chunk_bytes: 16,
            max_uncompressed_bytes: 16,
            ..VrTraceLimits::default()
        };
        let c_bomb = build_raw_container(
            1,
            4,
            &mk_chunk(4, u32::try_from(bomb_comp.len()).unwrap(), &bomb_comp),
            dummy_hash,
        );
        assert_eq!(
            decode_trace(&c_bomb, &bomb_lim),
            Err(VrTraceError::CompressionError("lz4 decompress failed"))
        );

        // Total decompressed < declared uncompressed_len.
        let c_total = build_raw_container(
            1,
            8,
            &mk_chunk(4, u32::try_from(valid_comp.len()).unwrap(), &valid_comp),
            dummy_hash,
        );
        assert_eq!(
            decode_trace(&c_total, &lim),
            Err(VrTraceError::CompressionError(
                "lz4 total uncompressed mismatch"
            ))
        );
    }

    #[test]
    fn decode_trace_enforces_record_loop_limits_trailing_bytes_and_end_guard() {
        let mk_stream = |stream: &[u8]| {
            build_raw_container(
                0,
                u64::try_from(stream.len()).unwrap(),
                stream,
                Xxh3Hash128::of(stream),
            )
        };

        // 1. max_records checked BEFORE decoding record (3rd record has unknown tag 0xFFFF).
        let mut s_recs = Vec::new();
        for tag in [0x0008_u16, 0x0108, 0xFFFF] {
            put_u16(&mut s_recs, tag);
            put_u32(&mut s_recs, 0);
        }
        let lim_2 = VrTraceLimits {
            max_records: 2,
            ..VrTraceLimits::default()
        };
        assert_eq!(
            decode_trace(&mk_stream(&s_recs), &lim_2),
            Err(VrTraceError::LimitExceeded {
                field: "max_records",
                actual: 3,
                limit: 2,
            })
        );

        // 2. max_record_payload_bytes checked before payload slice.
        let mut s_big = Vec::new();
        put_u16(&mut s_big, 0x0008);
        put_u32(&mut s_big, 5);
        s_big.extend_from_slice(&[0; 5]);
        let lim_p4 = VrTraceLimits {
            max_record_payload_bytes: 4,
            ..VrTraceLimits::default()
        };
        assert_eq!(
            decode_trace(&mk_stream(&s_big), &lim_p4),
            Err(VrTraceError::LimitExceeded {
                field: "max_record_payload_bytes",
                actual: 5,
                limit: 4,
            })
        );

        // 3. TrailingRecordBytes on SnapshotEnd with 1 extra payload byte.
        let mut s_trail = Vec::new();
        put_u16(&mut s_trail, 0x0008);
        put_u32(&mut s_trail, 1);
        s_trail.push(0x42);
        assert_eq!(
            decode_trace(&mk_stream(&s_trail), &VrTraceLimits::default()),
            Err(VrTraceError::TrailingRecordBytes {
                tag: 0x0008,
                extra: 1,
            })
        );

        // 4. EOF without End record fails with IncompleteTrace.
        let mut s_no_end = Vec::new();
        put_u16(&mut s_no_end, 0x0008);
        put_u32(&mut s_no_end, 0);
        assert_eq!(
            decode_trace(&mk_stream(&s_no_end), &VrTraceLimits::default()),
            Err(VrTraceError::IncompleteTrace)
        );
    }
}
