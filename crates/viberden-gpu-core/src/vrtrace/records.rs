//! Fixed little-endian binary record encoding and fail-closed decoding for `.vrtrace` v1.

use viberden_types::{
    AddressSpaceHandle, ByteLen, ChannelHandle, DepKind, DepTicket, DeviceAddr, FrameId, GpuVAddr,
    GuestPAddr, Handle, WorkSeq,
};

use super::types::{
    AddressSpaceKind, EngineState, MacroPosition, PixelFormat, PresentLayer, PresentTransform,
    RegWrite, SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VrTraceError as E,
    VrTraceLimits, VrTraceRecord as R, Xxh3Hash128,
};

pub(super) fn check_u64_cap(field: &'static str, actual: u64, limit: u64) -> Result<(), E> {
    if actual > limit {
        return Err(E::LimitExceeded {
            field,
            actual,
            limit,
        });
    }
    Ok(())
}

pub(super) fn check_u32_cap(field: &'static str, actual: usize, limit: u32) -> Result<u32, E> {
    check_u64_cap(
        field,
        u64::try_from(actual).unwrap_or(u64::MAX),
        u64::from(limit),
    )?;
    Ok(u32::try_from(actual).unwrap_or(u32::MAX))
}

pub(super) fn put_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_handle<D>(b: &mut Vec<u8>, h: Handle<D>) {
    put_u32(b, h.index());
    put_u32(b, h.generation());
}

fn put_len(b: &mut Vec<u8>, len: usize, field: &'static str) -> Result<(), E> {
    put_u32(b, check_u32_cap(field, len, u32::MAX)?);
    Ok(())
}

fn put_map(
    b: &mut Vec<u8>,
    sp: AddressSpaceHandle,
    va: u64,
    pa: GuestPAddr,
    len: ByteLen,
    tag: u16,
) -> u16 {
    put_handle(b, sp);
    put_u64(b, va);
    put_u64(b, pa.get());
    put_u64(b, len.get());
    tag
}

fn put_va_range(b: &mut Vec<u8>, sp: AddressSpaceHandle, va: u64, len: ByteLen, tag: u16) -> u16 {
    put_handle(b, sp);
    put_u64(b, va);
    put_u64(b, len.get());
    tag
}

/// Encodes one [`VrTraceRecord`] payload into `out` and returns its fixed `u16` wire tag.
pub(super) fn encode_record(rec: &R, out: &mut Vec<u8>) -> Result<u16, E> {
    Ok(match rec {
        R::AddressSpaceCreate {
            space,
            kind,
            address_bits,
        } => {
            put_handle(out, *space);
            out.push(*kind as u8);
            let bits =
                u8::try_from(*address_bits).map_err(|_| E::InvalidAddressBits(*address_bits))?;
            out.push(bits);
            0x0001
        }
        R::GmmuMap {
            space,
            gpu_va,
            paddr,
            len,
        } => put_map(out, *space, gpu_va.get(), *paddr, *len, 0x0002),
        R::SmmuMap {
            space,
            device_va,
            paddr,
            len,
        } => put_map(out, *space, device_va.get(), *paddr, *len, 0x0003),
        R::ChannelCreate {
            channel,
            address_space,
        } => {
            put_handle(out, *channel);
            put_handle(out, *address_space);
            0x0004
        }
        R::EngineState(st) => encode_engine_state(st, out)?,
        R::MemoryBlob { hash, data } => encode_blob(*hash, data, out)?,
        R::MemoryRangeRef {
            paddr,
            len,
            blob_hash,
            blob_offset,
        } => encode_range_ref(*paddr, *len, *blob_hash, *blob_offset, out),
        R::SnapshotEnd => 0x0008,
        R::SyncpointSnapshot { syncpoints } => encode_syncpoints(syncpoints, out)?,
        R::CpuWrite {
            paddr,
            work_seq,
            bytes,
        } => encode_cpu_write(*paddr, *work_seq, bytes, out)?,
        R::GpuSubmit {
            channel,
            work_seq,
            gpfifo_entries,
            inline_words,
        } => encode_gpu_submit(*channel, *work_seq, gpfifo_entries, inline_words, out)?,
        R::GmmuUnmap { space, gpu_va, len } => {
            put_va_range(out, *space, gpu_va.get(), *len, 0x0103)
        }
        R::SmmuUnmap {
            space,
            device_va,
            len,
        } => put_va_range(out, *space, device_va.get(), *len, 0x0104),
        R::SemaphoreRegionChange {
            space,
            gpu_va,
            len,
            enabled,
        } => {
            let tag = put_va_range(out, *space, gpu_va.get(), *len, 0x0105);
            out.push(u8::from(*enabled));
            tag
        }
        R::ChannelResume { channel, work_seq } => {
            put_handle(out, *channel);
            put_u64(out, work_seq.get());
            0x0106
        }
        R::Present {
            frame_id,
            layers,
            fences,
        } => encode_present(*frame_id, layers, fences, out)?,
        R::End => 0x0108,
    })
}

fn encode_blob(hash: Xxh3Hash128, data: &[u8], out: &mut Vec<u8>) -> Result<u16, E> {
    out.extend_from_slice(hash.as_bytes());
    put_len(out, data.len(), "max_blob_bytes")?;
    out.extend_from_slice(data);
    Ok(0x0006)
}

fn encode_range_ref(
    paddr: GuestPAddr,
    len: ByteLen,
    blob_hash: Xxh3Hash128,
    blob_offset: u32,
    out: &mut Vec<u8>,
) -> u16 {
    put_u64(out, paddr.get());
    put_u64(out, len.get());
    out.extend_from_slice(blob_hash.as_bytes());
    put_u32(out, blob_offset);
    0x0007
}

fn encode_cpu_write(
    paddr: GuestPAddr,
    work_seq: WorkSeq,
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<u16, E> {
    put_u64(out, paddr.get());
    put_u64(out, work_seq.get());
    put_len(out, bytes.len(), "max_record_payload_bytes")?;
    out.extend_from_slice(bytes);
    Ok(0x0101)
}

fn encode_syncpoints(syncpoints: &[SyncpointState], out: &mut Vec<u8>) -> Result<u16, E> {
    put_len(out, syncpoints.len(), "max_syncpoints")?;
    for sp in syncpoints {
        put_u32(out, sp.id);
        put_u64(out, sp.value);
    }
    Ok(0x0009)
}

fn encode_gpu_submit(
    ch: ChannelHandle,
    seq: WorkSeq,
    gp: &[u64],
    inl: &[u32],
    out: &mut Vec<u8>,
) -> Result<u16, E> {
    put_handle(out, ch);
    put_u64(out, seq.get());
    put_len(out, gp.len(), "max_gpfifo_entries")?;
    for &entry in gp {
        put_u64(out, entry);
    }
    put_len(out, inl.len(), "max_inline_words")?;
    for &word in inl {
        put_u32(out, word);
    }
    Ok(0x0102)
}

fn encode_engine_state(st: &EngineState, out: &mut Vec<u8>) -> Result<u16, E> {
    put_handle(out, st.channel);
    out.push(st.subchannel);
    put_u32(out, st.engine_class);
    match st.qmd_addr {
        None => out.push(0),
        Some(va) => {
            out.push(1);
            put_u64(out, va.get());
        }
    }
    put_len(out, st.regs.len(), "max_engine_regs")?;
    for r in &st.regs {
        put_u16(out, r.offset);
        put_u32(out, r.value);
    }
    put_len(out, st.macro_ram.len(), "max_macro_ram_words")?;
    for &w in &st.macro_ram {
        put_u32(out, w);
    }
    put_len(out, st.macro_positions.len(), "max_macro_positions")?;
    for mp in &st.macro_positions {
        put_u16(out, mp.index);
        put_u32(out, mp.start_word);
    }
    Ok(0x0005)
}

fn encode_present(
    frame_id: FrameId,
    layers: &[PresentLayer],
    fences: &[DepTicket],
    out: &mut Vec<u8>,
) -> Result<u16, E> {
    put_u64(out, frame_id.get());
    put_len(out, layers.len(), "max_present_layers")?;
    for l in layers {
        match l.backing {
            SurfaceBacking::GuestPhysical { paddr } => {
                out.push(0);
                put_u64(out, paddr.get());
            }
            SurfaceBacking::GpuVirtual {
                address_space,
                gpu_va,
            } => {
                out.push(1);
                put_handle(out, address_space);
                put_u64(out, gpu_va.get());
            }
        }
        match l.layout {
            SurfaceMemoryLayout::Linear { stride_bytes } => {
                out.push(0);
                put_u32(out, stride_bytes);
            }
            SurfaceMemoryLayout::TegraBlockLinear {
                block_height_log2: h,
                block_depth_log2: d,
            } => out.extend_from_slice(&[1, h, d]),
        }
        put_u32(out, l.width);
        put_u32(out, l.height);
        out.push(l.format as u8);
        put_u32(out, l.crop.x);
        put_u32(out, l.crop.y);
        put_u32(out, l.crop.width);
        put_u32(out, l.crop.height);
        out.push(l.transform as u8);
    }
    put_len(out, fences.len(), "max_present_fences")?;
    for f in fences {
        out.push(match f.kind {
            DepKind::Syncpoint => 0,
            DepKind::Semaphore => 1,
            DepKind::Barrier => 2,
        });
        put_u32(out, f.id);
        put_u64(out, f.value);
    }
    Ok(0x0107)
}

/// Bounds-checked, zero-panic little-endian cursor shared by `wire.rs` and `records.rs`.
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(super) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(super) const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub(super) fn take(&mut self, n: usize, ctx: &'static str) -> Result<&'a [u8], E> {
        let end = self.pos.checked_add(n).ok_or(E::UnexpectedEof(ctx))?;
        let slice = self.bytes.get(self.pos..end).ok_or(E::UnexpectedEof(ctx))?;
        self.pos = end;
        Ok(slice)
    }

    pub(super) fn array<const N: usize>(&mut self, ctx: &'static str) -> Result<[u8; N], E> {
        self.take(N, ctx)?
            .try_into()
            .map_err(|_| E::UnexpectedEof(ctx))
    }

    pub(super) fn u8(&mut self, ctx: &'static str) -> Result<u8, E> {
        Ok(self.array::<1>(ctx)?[0])
    }

    pub(super) fn u16(&mut self, ctx: &'static str) -> Result<u16, E> {
        Ok(u16::from_le_bytes(self.array::<2>(ctx)?))
    }

    pub(super) fn u32(&mut self, ctx: &'static str) -> Result<u32, E> {
        Ok(u32::from_le_bytes(self.array::<4>(ctx)?))
    }

    pub(super) fn u64(&mut self, ctx: &'static str) -> Result<u64, E> {
        Ok(u64::from_le_bytes(self.array::<8>(ctx)?))
    }

    fn bool(&mut self, ctx: &'static str) -> Result<bool, E> {
        match self.u8(ctx)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(E::InvalidWireValue(ctx)),
        }
    }

    fn handle<D>(&mut self, ctx: &'static str) -> Result<Handle<D>, E> {
        let (idx, generation) = (self.u32(ctx)?, self.u32(ctx)?);
        Handle::from_raw_parts(idx, generation).ok_or(E::InvalidWireValue("handle generation"))
    }

    fn vec_len(&mut self, field: &'static str, cap: usize, min_elem: u64) -> Result<usize, E> {
        let count = u64::from(self.u32(field)?);
        check_u64_cap(field, count, u64::try_from(cap).unwrap_or(u64::MAX))?;
        let need = count.checked_mul(min_elem).ok_or(E::UnexpectedEof(field))?;
        if need > u64::try_from(self.remaining()).unwrap_or(u64::MAX) {
            return Err(E::UnexpectedEof(field));
        }
        Ok(usize::try_from(count).unwrap_or(0))
    }

    fn read_vec<T>(
        &mut self,
        field: &'static str,
        cap: usize,
        min_elem: u64,
        mut f: impl FnMut(&mut Self) -> Result<T, E>,
    ) -> Result<Vec<T>, E> {
        let n = self.vec_len(field, cap, min_elem)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }

    fn read_bytes(&mut self, field: &'static str, cap: usize) -> Result<Vec<u8>, E> {
        let n = self.vec_len(field, cap, 1)?;
        Ok(self.take(n, field)?.to_vec())
    }
}

/// Decodes one record from its exact `payload` slice and rejects any unconsumed trailing bytes.
pub(super) fn decode_record_exact(tag: u16, payload: &[u8], l: &VrTraceLimits) -> Result<R, E> {
    let mut r = Reader::new(payload);
    let rec = decode_record(tag, &mut r, l)?;
    if r.remaining() != 0 {
        return Err(E::TrailingRecordBytes {
            tag,
            extra: r.remaining(),
        });
    }
    Ok(rec)
}

fn decode_record(tag: u16, r: &mut Reader<'_>, l: &VrTraceLimits) -> Result<R, E> {
    Ok(match tag {
        0x0001 => R::AddressSpaceCreate {
            space: r.handle("space")?,
            kind: match r.u8("address_space_kind")? {
                0 => AddressSpaceKind::Gmmu,
                1 => AddressSpaceKind::Smmu,
                _ => return Err(E::InvalidWireValue("address_space_kind")),
            },
            address_bits: u32::from(r.u8("address_bits")?),
        },
        0x0002 => R::GmmuMap {
            space: r.handle("space")?,
            gpu_va: GpuVAddr::new(r.u64("gpu_va")?),
            paddr: GuestPAddr::new(r.u64("paddr")?),
            len: ByteLen::new(r.u64("len")?),
        },
        0x0003 => R::SmmuMap {
            space: r.handle("space")?,
            device_va: DeviceAddr::new(r.u64("device_va")?),
            paddr: GuestPAddr::new(r.u64("paddr")?),
            len: ByteLen::new(r.u64("len")?),
        },
        0x0004 => R::ChannelCreate {
            channel: r.handle("channel")?,
            address_space: r.handle("address_space")?,
        },
        0x0005 => R::EngineState(Box::new(decode_engine_state(r, l)?)),
        0x0006 => R::MemoryBlob {
            hash: Xxh3Hash128::from_bytes(r.array::<16>("blob_hash")?),
            data: r.read_bytes(
                "max_blob_bytes",
                usize::try_from(l.max_blob_bytes).unwrap_or(usize::MAX),
            )?,
        },
        0x0007 => R::MemoryRangeRef {
            paddr: GuestPAddr::new(r.u64("paddr")?),
            len: ByteLen::new(r.u64("len")?),
            blob_hash: Xxh3Hash128::from_bytes(r.array::<16>("blob_hash")?),
            blob_offset: r.u32("blob_offset")?,
        },
        0x0008 => R::SnapshotEnd,
        0x0009 => R::SyncpointSnapshot {
            syncpoints: r.read_vec("max_syncpoints", l.max_syncpoints, 12, |r| {
                Ok(SyncpointState {
                    id: r.u32("syncpoint_id")?,
                    value: r.u64("syncpoint_value")?,
                })
            })?,
        },
        0x0101 => R::CpuWrite {
            paddr: GuestPAddr::new(r.u64("paddr")?),
            work_seq: WorkSeq::new(r.u64("work_seq")?),
            bytes: r.read_bytes(
                "cpu_write_bytes",
                usize::try_from(l.max_record_payload_bytes).unwrap_or(usize::MAX),
            )?,
        },
        0x0102 => R::GpuSubmit {
            channel: r.handle("channel")?,
            work_seq: WorkSeq::new(r.u64("work_seq")?),
            gpfifo_entries: r.read_vec("max_gpfifo_entries", l.max_gpfifo_entries, 8, |r| {
                r.u64("gpfifo_entry")
            })?,
            inline_words: r.read_vec("max_inline_words", l.max_inline_words, 4, |r| {
                r.u32("inline_word")
            })?,
        },
        0x0103 => R::GmmuUnmap {
            space: r.handle("space")?,
            gpu_va: GpuVAddr::new(r.u64("gpu_va")?),
            len: ByteLen::new(r.u64("len")?),
        },
        0x0104 => R::SmmuUnmap {
            space: r.handle("space")?,
            device_va: DeviceAddr::new(r.u64("device_va")?),
            len: ByteLen::new(r.u64("len")?),
        },
        0x0105 => R::SemaphoreRegionChange {
            space: r.handle("space")?,
            gpu_va: GpuVAddr::new(r.u64("gpu_va")?),
            len: ByteLen::new(r.u64("len")?),
            enabled: r.bool("semaphore_enabled")?,
        },
        0x0106 => R::ChannelResume {
            channel: r.handle("channel")?,
            work_seq: WorkSeq::new(r.u64("work_seq")?),
        },
        0x0107 => decode_present(r, l)?,
        0x0108 => R::End,
        other => return Err(E::UnknownRecordTag(other)),
    })
}

fn decode_engine_state(r: &mut Reader<'_>, l: &VrTraceLimits) -> Result<EngineState, E> {
    let channel = r.handle("channel")?;
    let subchannel = r.u8("subchannel")?;
    let engine_class = r.u32("engine_class")?;
    let qmd_addr = match r.u8("qmd_tag")? {
        0 => None,
        1 => Some(GpuVAddr::new(r.u64("qmd_addr")?)),
        _ => return Err(E::InvalidWireValue("qmd_addr option")),
    };
    let regs = r.read_vec("max_engine_regs", l.max_engine_regs, 6, |r| {
        Ok(RegWrite {
            offset: r.u16("reg_offset")?,
            value: r.u32("reg_value")?,
        })
    })?;
    let macro_ram = r.read_vec("max_macro_ram_words", l.max_macro_ram_words, 4, |r| {
        r.u32("macro_word")
    })?;
    let macro_positions = r.read_vec("max_macro_positions", l.max_macro_positions, 6, |r| {
        Ok(MacroPosition {
            index: r.u16("macro_index")?,
            start_word: r.u32("macro_start_word")?,
        })
    })?;
    Ok(EngineState {
        channel,
        subchannel,
        engine_class,
        qmd_addr,
        regs,
        macro_ram,
        macro_positions,
    })
}

fn decode_present(r: &mut Reader<'_>, l: &VrTraceLimits) -> Result<R, E> {
    let frame_id = FrameId::new(r.u64("frame_id")?);
    let layers = r.read_vec("max_present_layers", l.max_present_layers, 38, decode_layer)?;
    let fences = r.read_vec("max_present_fences", l.max_present_fences, 13, |r| {
        let kind = match r.u8("dep_kind")? {
            0 => DepKind::Syncpoint,
            1 => DepKind::Semaphore,
            2 => DepKind::Barrier,
            _ => return Err(E::InvalidWireValue("dep_kind")),
        };
        Ok(DepTicket {
            kind,
            id: r.u32("dep_id")?,
            value: r.u64("dep_value")?,
        })
    })?;
    Ok(R::Present {
        frame_id,
        layers,
        fences,
    })
}

fn decode_layer(r: &mut Reader<'_>) -> Result<PresentLayer, E> {
    let backing = match r.u8("backing_tag")? {
        0 => SurfaceBacking::GuestPhysical {
            paddr: GuestPAddr::new(r.u64("backing_paddr")?),
        },
        1 => SurfaceBacking::GpuVirtual {
            address_space: r.handle("backing_space")?,
            gpu_va: GpuVAddr::new(r.u64("backing_gpu_va")?),
        },
        _ => return Err(E::InvalidWireValue("surface_backing")),
    };
    let layout = match r.u8("layout_tag")? {
        0 => SurfaceMemoryLayout::Linear {
            stride_bytes: r.u32("stride_bytes")?,
        },
        1 => SurfaceMemoryLayout::TegraBlockLinear {
            block_height_log2: r.u8("block_height_log2")?,
            block_depth_log2: r.u8("block_depth_log2")?,
        },
        _ => return Err(E::InvalidWireValue("surface_memory_layout")),
    };
    let (width, height) = (r.u32("layer_width")?, r.u32("layer_height")?);
    let format = match r.u8("pixel_format")? {
        0 => PixelFormat::Rgba8Unorm,
        1 => PixelFormat::Bgra8Unorm,
        2 => PixelFormat::Rgba8Srgb,
        3 => PixelFormat::Rgb565Unorm,
        4 => PixelFormat::A2B10G10R10Unorm,
        5 => PixelFormat::Rgba16Float,
        _ => return Err(E::InvalidWireValue("pixel_format")),
    };
    let crop = SurfaceRect {
        x: r.u32("crop_x")?,
        y: r.u32("crop_y")?,
        width: r.u32("crop_w")?,
        height: r.u32("crop_h")?,
    };
    let transform = match r.u8("present_transform")? {
        0 => PresentTransform::Identity,
        1 => PresentTransform::FlipH,
        2 => PresentTransform::FlipV,
        3 => PresentTransform::Rotate90,
        4 => PresentTransform::Rotate180,
        5 => PresentTransform::Rotate270,
        6 => PresentTransform::FlipHRotate90,
        7 => PresentTransform::FlipVRotate90,
        _ => return Err(E::InvalidWireValue("present_transform")),
    };
    Ok(PresentLayer {
        backing,
        layout,
        width,
        height,
        format,
        crop,
        transform,
    })
}

#[cfg(test)]
mod tests {
    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, DepKind, DepTicket, DeviceAddr, FrameId,
        GpuVAddr, GuestPAddr, WorkSeq,
    };

    use super::{decode_record_exact, encode_record, put_u32, put_u64};
    use crate::vrtrace::{
        AddressSpaceKind, EngineState, MacroPosition, PixelFormat, PresentLayer, PresentTransform,
        RegWrite, SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VrTraceError,
        VrTraceLimits, VrTraceRecord, Xxh3Hash128,
    };

    fn h_space(idx: u32) -> AddressSpaceHandle {
        AddressSpaceHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn h_chan(idx: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn mk_layer(
        backing: SurfaceBacking,
        layout: SurfaceMemoryLayout,
        format: PixelFormat,
        transform: PresentTransform,
    ) -> PresentLayer {
        PresentLayer {
            backing,
            layout,
            width: 32,
            height: 16,
            format,
            crop: SurfaceRect {
                x: 1,
                y: 2,
                width: 16,
                height: 8,
            },
            transform,
        }
    }

    fn assert_round_trip_cases(cases: Vec<(u16, VrTraceRecord)>) {
        let limits = VrTraceLimits::default();
        for (expected_tag, rec) in cases {
            let mut buf = Vec::new();
            let tag = encode_record(&rec, &mut buf).unwrap();
            assert_eq!(tag, expected_tag);
            assert_eq!(decode_record_exact(tag, &buf, &limits), Ok(rec));
            buf.push(0xAA);
            assert_eq!(
                decode_record_exact(tag, &buf, &limits),
                Err(VrTraceError::TrailingRecordBytes { tag, extra: 1 })
            );
        }
    }

    #[test]
    fn record_codec_round_trips_snapshot_variants() {
        let data = vec![1, 2, 3, 4];
        let hash = Xxh3Hash128::of(&data);
        let cases: Vec<(u16, VrTraceRecord)> = vec![
            (
                0x0001,
                VrTraceRecord::AddressSpaceCreate {
                    space: h_space(0),
                    kind: AddressSpaceKind::Gmmu,
                    address_bits: 40,
                },
            ),
            (
                0x0001,
                VrTraceRecord::AddressSpaceCreate {
                    space: h_space(1),
                    kind: AddressSpaceKind::Smmu,
                    address_bits: 32,
                },
            ),
            (
                0x0002,
                VrTraceRecord::GmmuMap {
                    space: h_space(0),
                    gpu_va: GpuVAddr::new(0x1000),
                    paddr: GuestPAddr::new(0x2000),
                    len: ByteLen::new(0x3000),
                },
            ),
            (
                0x0003,
                VrTraceRecord::SmmuMap {
                    space: h_space(1),
                    device_va: DeviceAddr::new(0x4000),
                    paddr: GuestPAddr::new(0x5000),
                    len: ByteLen::new(0x1000),
                },
            ),
            (
                0x0004,
                VrTraceRecord::ChannelCreate {
                    channel: h_chan(0),
                    address_space: h_space(0),
                },
            ),
            (
                0x0005,
                VrTraceRecord::EngineState(Box::new(EngineState {
                    channel: h_chan(0),
                    subchannel: 0,
                    engine_class: 0xB197,
                    qmd_addr: None,
                    regs: vec![RegWrite {
                        offset: 0x10,
                        value: 0x20,
                    }],
                    macro_ram: vec![0xDEAD_BEEF],
                    macro_positions: vec![MacroPosition {
                        index: 1,
                        start_word: 0,
                    }],
                })),
            ),
            (
                0x0005,
                VrTraceRecord::EngineState(Box::new(EngineState {
                    channel: h_chan(0),
                    subchannel: 1,
                    engine_class: 0xB1C0,
                    qmd_addr: Some(GpuVAddr::new(0x8000)),
                    regs: Vec::new(),
                    macro_ram: Vec::new(),
                    macro_positions: Vec::new(),
                })),
            ),
            (0x0006, VrTraceRecord::MemoryBlob { hash, data }),
            (
                0x0007,
                VrTraceRecord::MemoryRangeRef {
                    paddr: GuestPAddr::new(0x1000),
                    len: ByteLen::new(4),
                    blob_hash: hash,
                    blob_offset: 0,
                },
            ),
            (0x0008, VrTraceRecord::SnapshotEnd),
            (
                0x0009,
                VrTraceRecord::SyncpointSnapshot {
                    syncpoints: vec![SyncpointState { id: 7, value: 99 }],
                },
            ),
        ];
        assert_round_trip_cases(cases);
    }

    #[test]
    fn record_codec_round_trips_stream_variants() {
        let cases: Vec<(u16, VrTraceRecord)> = vec![
            (
                0x0101,
                VrTraceRecord::CpuWrite {
                    paddr: GuestPAddr::new(0x1000),
                    work_seq: WorkSeq::new(1),
                    bytes: vec![9, 8, 7],
                },
            ),
            (
                0x0102,
                VrTraceRecord::GpuSubmit {
                    channel: h_chan(0),
                    work_seq: WorkSeq::new(2),
                    gpfifo_entries: vec![0x1122_3344_5566_7788],
                    inline_words: vec![0xCAFE_BABE],
                },
            ),
            (
                0x0103,
                VrTraceRecord::GmmuUnmap {
                    space: h_space(0),
                    gpu_va: GpuVAddr::new(0x1000),
                    len: ByteLen::new(0x1000),
                },
            ),
            (
                0x0104,
                VrTraceRecord::SmmuUnmap {
                    space: h_space(1),
                    device_va: DeviceAddr::new(0x4000),
                    len: ByteLen::new(0x1000),
                },
            ),
            (
                0x0105,
                VrTraceRecord::SemaphoreRegionChange {
                    space: h_space(0),
                    gpu_va: GpuVAddr::new(0x1004),
                    len: ByteLen::new(4),
                    enabled: true,
                },
            ),
            (
                0x0105,
                VrTraceRecord::SemaphoreRegionChange {
                    space: h_space(0),
                    gpu_va: GpuVAddr::new(0x1004),
                    len: ByteLen::new(4),
                    enabled: false,
                },
            ),
            (
                0x0106,
                VrTraceRecord::ChannelResume {
                    channel: h_chan(0),
                    work_seq: WorkSeq::new(3),
                },
            ),
            (0x0108, VrTraceRecord::End),
        ];
        assert_round_trip_cases(cases);
    }

    #[test]
    fn record_codec_round_trips_present_subtypes() {
        let formats = [
            PixelFormat::Rgba8Unorm,
            PixelFormat::Bgra8Unorm,
            PixelFormat::Rgba8Srgb,
            PixelFormat::Rgb565Unorm,
            PixelFormat::A2B10G10R10Unorm,
            PixelFormat::Rgba16Float,
        ];
        let transforms = [
            PresentTransform::Identity,
            PresentTransform::FlipH,
            PresentTransform::FlipV,
            PresentTransform::Rotate90,
            PresentTransform::Rotate180,
            PresentTransform::Rotate270,
            PresentTransform::FlipHRotate90,
            PresentTransform::FlipVRotate90,
        ];
        let layers: Vec<PresentLayer> = transforms
            .iter()
            .enumerate()
            .map(|(i, &tr)| {
                let backing = if i % 4 < 2 {
                    SurfaceBacking::GuestPhysical {
                        paddr: GuestPAddr::new(0x1000),
                    }
                } else {
                    SurfaceBacking::GpuVirtual {
                        address_space: h_space(0),
                        gpu_va: GpuVAddr::new(0x2000),
                    }
                };
                let layout = if i % 2 == 0 {
                    SurfaceMemoryLayout::Linear { stride_bytes: 256 }
                } else {
                    SurfaceMemoryLayout::TegraBlockLinear {
                        block_height_log2: 4,
                        block_depth_log2: 2,
                    }
                };
                mk_layer(backing, layout, formats[i % formats.len()], tr)
            })
            .collect();
        // Lock the 38-byte minimum PresentLayer encoding (GuestPhysical 9B + TegraBlockLinear 3B + 26B).
        let mut min_present = Vec::new();
        let _ = encode_record(
            &VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![layers[1]],
                fences: Vec::new(),
            },
            &mut min_present,
        )
        .unwrap();
        assert_eq!(min_present.len(), 8 + 4 + 38 + 4);
        assert_round_trip_cases(vec![(
            0x0107,
            VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers,
                fences: vec![
                    DepTicket {
                        kind: DepKind::Syncpoint,
                        id: 1,
                        value: 10,
                    },
                    DepTicket {
                        kind: DepKind::Semaphore,
                        id: 2,
                        value: 20,
                    },
                    DepTicket {
                        kind: DepKind::Barrier,
                        id: 3,
                        value: 30,
                    },
                ],
            },
        )]);
    }

    #[test]
    fn record_decoder_rejects_bad_tags_discriminants_and_zero_gen_handles() {
        let lim = VrTraceLimits::default();
        assert_eq!(
            decode_record_exact(0x7777, &[], &lim),
            Err(VrTraceError::UnknownRecordTag(0x7777))
        );
        // Encode rejects address_bits > u8::MAX.
        let mut out = Vec::new();
        assert_eq!(
            encode_record(
                &VrTraceRecord::AddressSpaceCreate {
                    space: h_space(0),
                    kind: AddressSpaceKind::Gmmu,
                    address_bits: 256,
                },
                &mut out,
            ),
            Err(VrTraceError::InvalidAddressBits(256))
        );
        // Handle with generation == 0 rejected.
        let zero_gen = [0_u8; 10];
        assert_eq!(
            decode_record_exact(0x0001, &zero_gen, &lim),
            Err(VrTraceError::InvalidWireValue("handle generation"))
        );
        // Bad AddressSpaceKind (2).
        let mut bad_kind = Vec::new();
        put_u32(&mut bad_kind, 0);
        put_u32(&mut bad_kind, 1);
        bad_kind.extend_from_slice(&[2, 40]);
        assert_eq!(
            decode_record_exact(0x0001, &bad_kind, &lim),
            Err(VrTraceError::InvalidWireValue("address_space_kind"))
        );
        // Bad bool (2) in SemaphoreRegionChange.
        let mut bad_bool = Vec::new();
        let _ = encode_record(
            &VrTraceRecord::SemaphoreRegionChange {
                space: h_space(0),
                gpu_va: GpuVAddr::ZERO,
                len: ByteLen::new(4),
                enabled: true,
            },
            &mut bad_bool,
        )
        .unwrap();
        *bad_bool.last_mut().unwrap() = 2;
        assert_eq!(
            decode_record_exact(0x0105, &bad_bool, &lim),
            Err(VrTraceError::InvalidWireValue("semaphore_enabled"))
        );
        // Bad qmd_addr option tag (2) in EngineState.
        let mut bad_qmd = Vec::new();
        let _ = encode_record(
            &VrTraceRecord::EngineState(Box::new(EngineState {
                channel: h_chan(0),
                subchannel: 0,
                engine_class: 1,
                qmd_addr: None,
                regs: Vec::new(),
                macro_ram: Vec::new(),
                macro_positions: Vec::new(),
            })),
            &mut bad_qmd,
        )
        .unwrap();
        bad_qmd[13] = 2;
        assert_eq!(
            decode_record_exact(0x0005, &bad_qmd, &lim),
            Err(VrTraceError::InvalidWireValue("qmd_addr option"))
        );
        // Bad discriminants in Present: backing, layout, format, transform, dep_kind.
        let mut present = Vec::new();
        let _ = encode_record(
            &VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![mk_layer(
                    SurfaceBacking::GuestPhysical {
                        paddr: GuestPAddr::ZERO,
                    },
                    SurfaceMemoryLayout::Linear { stride_bytes: 128 },
                    PixelFormat::Rgba8Unorm,
                    PresentTransform::Identity,
                )],
                fences: vec![DepTicket {
                    kind: DepKind::Syncpoint,
                    id: 0,
                    value: 1,
                }],
            },
            &mut present,
        )
        .unwrap();
        // Offsets inside Present payload: frame_id(8) + layer_count(4) = 12:
        // [12]=backing_tag, [21]=layout_tag, [34]=format, [51]=transform, [56]=dep_kind.
        for (idx, expected) in [
            (12, "surface_backing"),
            (21, "surface_memory_layout"),
            (34, "pixel_format"),
            (51, "present_transform"),
            (56, "dep_kind"),
        ] {
            let mut mutated = present.clone();
            mutated[idx] = 99;
            assert_eq!(
                decode_record_exact(0x0107, &mutated, &lim),
                Err(VrTraceError::InvalidWireValue(expected))
            );
        }
    }

    #[test]
    fn record_decoder_enforces_vec_cap_and_min_elem_preallocation_guards() {
        let lim = VrTraceLimits {
            max_blob_bytes: 4,
            max_syncpoints: 2,
            max_engine_regs: 2,
            max_macro_ram_words: 2,
            max_macro_positions: 2,
            max_gpfifo_entries: 2,
            max_inline_words: 2,
            max_present_layers: 2,
            max_present_fences: 2,
            max_record_payload_bytes: 4,
            ..VrTraceLimits::default()
        };

        // Helper: prefix + count + (tail_bytes of zero).
        let check = |tag: u16, prefix: &[u8], count: u32, tail_len: usize| {
            let mut buf = prefix.to_vec();
            put_u32(&mut buf, count);
            buf.resize(buf.len() + tail_len, 0);
            decode_record_exact(tag, &buf, &lim)
        };

        // SyncpointSnapshot (min_elem=12, cap=2): cap exceeded with 0 tail -> LimitExceeded; count=2 with 23 B -> EOF.
        assert_eq!(
            check(0x0009, &[], 3, 0),
            Err(VrTraceError::LimitExceeded {
                field: "max_syncpoints",
                actual: 3,
                limit: 2,
            })
        );
        assert_eq!(
            check(0x0009, &[], 2, 23),
            Err(VrTraceError::UnexpectedEof("max_syncpoints"))
        );

        // MemoryBlob (min_elem=1, cap=4): 16B hash prefix.
        assert_eq!(
            check(0x0006, &[0; 16], 5, 0),
            Err(VrTraceError::LimitExceeded {
                field: "max_blob_bytes",
                actual: 5,
                limit: 4,
            })
        );
        assert_eq!(
            check(0x0006, &[0; 16], 4, 3),
            Err(VrTraceError::UnexpectedEof("max_blob_bytes"))
        );

        // CpuWrite (min_elem=1, cap=4): paddr(8) + work_seq(8).
        assert_eq!(
            check(0x0101, &[0; 16], 5, 0),
            Err(VrTraceError::LimitExceeded {
                field: "cpu_write_bytes",
                actual: 5,
                limit: 4,
            })
        );
        assert_eq!(
            check(0x0101, &[0; 16], 4, 3),
            Err(VrTraceError::UnexpectedEof("cpu_write_bytes"))
        );
    }

    #[test]
    fn record_decoder_enforces_gpu_engine_and_present_vec_guards() {
        let lim = VrTraceLimits {
            max_engine_regs: 2,
            max_macro_ram_words: 2,
            max_macro_positions: 2,
            max_gpfifo_entries: 2,
            max_inline_words: 2,
            max_present_layers: 2,
            max_present_fences: 2,
            ..VrTraceLimits::default()
        };
        let check = |tag: u16, prefix: &[u8], count: u32, tail_len: usize| {
            let mut buf = prefix.to_vec();
            put_u32(&mut buf, count);
            buf.resize(buf.len() + tail_len, 0);
            decode_record_exact(tag, &buf, &lim)
        };

        // GpuSubmit: channel(idx=0,gen=1) + work_seq(8) -> gpfifo (min_elem=8), then inline (min_elem=4).
        let mut gp_pfx = Vec::new();
        put_u32(&mut gp_pfx, 0);
        put_u32(&mut gp_pfx, 1);
        put_u64(&mut gp_pfx, 1);
        assert_eq!(
            check(0x0102, &gp_pfx, 3, 0),
            Err(VrTraceError::LimitExceeded {
                field: "max_gpfifo_entries",
                actual: 3,
                limit: 2,
            })
        );
        assert_eq!(
            check(0x0102, &gp_pfx, 2, 15),
            Err(VrTraceError::UnexpectedEof("max_gpfifo_entries"))
        );
        let mut inl_pfx = gp_pfx;
        put_u32(&mut inl_pfx, 0); // 0 gpfifo entries
        assert_eq!(
            check(0x0102, &inl_pfx, 3, 0),
            Err(VrTraceError::LimitExceeded {
                field: "max_inline_words",
                actual: 3,
                limit: 2,
            })
        );
        assert_eq!(
            check(0x0102, &inl_pfx, 2, 7),
            Err(VrTraceError::UnexpectedEof("max_inline_words"))
        );

        // EngineState: channel(8)+sub(1)+class(4)+qmd_none(1) -> regs(6B), macro_ram(4B), macro_pos(6B).
        let mut eng_pfx = vec![0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        assert_eq!(
            check(0x0005, &eng_pfx, 2, 11),
            Err(VrTraceError::UnexpectedEof("max_engine_regs"))
        );
        put_u32(&mut eng_pfx, 0); // 0 regs
        assert_eq!(
            check(0x0005, &eng_pfx, 2, 7),
            Err(VrTraceError::UnexpectedEof("max_macro_ram_words"))
        );
        put_u32(&mut eng_pfx, 0); // 0 macro_ram
        assert_eq!(
            check(0x0005, &eng_pfx, 2, 11),
            Err(VrTraceError::UnexpectedEof("max_macro_positions"))
        );

        // Present: frame_id(8) -> layers(38B), fences(13B).
        let mut pres_pfx = Vec::new();
        put_u64(&mut pres_pfx, 1);
        assert_eq!(
            check(0x0107, &pres_pfx, 2, 75),
            Err(VrTraceError::UnexpectedEof("max_present_layers"))
        );
        put_u32(&mut pres_pfx, 0); // 0 layers
        assert_eq!(
            check(0x0107, &pres_pfx, 2, 25),
            Err(VrTraceError::UnexpectedEof("max_present_fences"))
        );
    }
}
