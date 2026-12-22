//! Tegra X1 NVDEC (`/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1`) register file and codec dispatch
//! (H.264, VP8, VP9), pure Layer 1 (`#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::backend::{Picture, StreamDecoder, VideoBackend};
use crate::codec::Codec;

use super::vp9::Vp9Composer;
use super::{Host1xFrameQueue, Host1xMemory, Host1xVideoError, MAX_NVDEC_BITSTREAM_BYTES};

/// Total 32-bit register slots in the Tegra X1 NVDEC register file (`0x178` words).
pub const NVDEC_NUM_REGS: usize = 0x178;

/// NVDEC indirect register word offsets (`Vibeden/src/video_core/host1x/nvdec_common.h`).
pub mod reg {
    pub const SET_APPLICATION_ID: u32 = 0x080;
    pub const EXECUTE: u32 = 0x0C0;
    pub const CONTROL_PARAMS: u32 = 0x100;
    pub const PICTURE_INFO_OFFSET: u32 = 0x101;
    pub const FRAME_BITSTREAM_OFFSET: u32 = 0x102;
    pub const SURFACE_LUMA_BASE: u32 = 0x10C;
    pub const SURFACE_LUMA_COUNT: usize = 17;
    pub const SURFACE_CHROMA_BASE: u32 = 0x11D;
    pub const VP9_PROB_TAB_BUFFER_OFFSET: u32 = 0x170;
}

/// Tegra X1 NVDEC `SET_APPLICATION_ID` wire values.
pub mod codec_id {
    pub const H264: u32 = 0x3;
    pub const VP8: u32 = 0x5;
    pub const H265: u32 = 0x7;
    pub const VP9: u32 = 0x9;
}

const H264_CONTEXT_BYTES: usize = 0x2FC;
const VP8_PIC_INFO_BYTES: usize = 0xC0;
const MAX_PENDING_OFFSETS: usize = 128;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FrameOffsets {
    pub luma: u64,
    pub luma_bottom: u64,
    pub interlaced: bool,
    pub hidden: bool,
}

#[derive(Debug)]
enum ActiveCodec {
    H264(H264Composer),
    Vp8,
    Vp9(Box<Vp9Composer>),
}

/// Per-FD NVDEC channel state: full register file, active codec composer, and `StreamDecoder`.
pub struct NvdecChannel {
    fd: i32,
    backend: Arc<dyn VideoBackend>,
    regs: [u32; NVDEC_NUM_REGS],
    codec_raw: u32,
    active_codec: Option<ActiveCodec>,
    decoder: Option<Box<dyn StreamDecoder>>,
    next_seq: u64,
    pending_offsets: BTreeMap<u64, FrameOffsets>,
    bitstream_scratch: Vec<u8>,
    pictures_scratch: Vec<Picture>,
}

impl std::fmt::Debug for NvdecChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvdecChannel")
            .field("fd", &self.fd)
            .field("codec_raw", &self.codec_raw)
            .field("decoder_open", &self.decoder.is_some())
            .finish_non_exhaustive()
    }
}

impl NvdecChannel {
    /// Creates a new NVDEC channel bound to `fd`.
    #[must_use]
    pub fn new(fd: i32, backend: Arc<dyn VideoBackend>) -> Self {
        Self {
            fd,
            backend,
            regs: [0u32; NVDEC_NUM_REGS],
            codec_raw: 0,
            active_codec: None,
            decoder: None,
            next_seq: 1,
            pending_offsets: BTreeMap::new(),
            bitstream_scratch: Vec::new(),
            pictures_scratch: Vec::new(),
        }
    }

    /// Processes a single NVDEC indirect register write. Returns `Ok(true)` if `EXECUTE` ran.
    pub fn process_method(
        &mut self,
        method: u32,
        arg: u32,
        mem: &mut dyn Host1xMemory,
        frame_queue: &mut Host1xFrameQueue,
    ) -> Result<bool, Host1xVideoError> {
        let Some(slot) = usize::try_from(method)
            .ok()
            .and_then(|idx| self.regs.get_mut(idx))
        else {
            return Err(Host1xVideoError::DecodeFailed(format!(
                "NVDEC register offset {method:#x} out of range"
            )));
        };
        *slot = arg;
        match method {
            reg::SET_APPLICATION_ID => {
                self.select_codec(arg)?;
                Ok(false)
            }
            reg::EXECUTE => {
                self.execute(mem, frame_queue)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn reg_addr(&self, offset: u32) -> u64 {
        usize::try_from(offset)
            .ok()
            .and_then(|idx| self.regs.get(idx))
            .map_or(0, |&raw| u64::from(raw) << 8)
    }

    pub(crate) fn surface_luma_addr(&self, index: usize) -> u64 {
        if index >= reg::SURFACE_LUMA_COUNT {
            return 0;
        }
        let reg_idx = usize::try_from(reg::SURFACE_LUMA_BASE)
            .unwrap_or(0)
            .saturating_add(index);
        self.regs.get(reg_idx).map_or(0, |&raw| u64::from(raw) << 8)
    }

    fn select_codec(&mut self, application_id: u32) -> Result<(), Host1xVideoError> {
        if self.active_codec.is_some() && self.codec_raw == application_id {
            return Ok(());
        }
        let (codec_enum, composer) = match application_id {
            codec_id::H264 => (Codec::H264, ActiveCodec::H264(H264Composer::default())),
            codec_id::VP8 => (Codec::Vp8, ActiveCodec::Vp8),
            codec_id::VP9 => (Codec::Vp9, ActiveCodec::Vp9(Box::default())),
            other => return Err(Host1xVideoError::UnsupportedCodec(other)),
        };
        let decoder = self
            .backend
            .open(codec_enum, &[])
            .map_err(|e| Host1xVideoError::DecoderUnavailable(e.to_string()))?;
        self.codec_raw = application_id;
        self.active_codec = Some(composer);
        self.decoder = Some(decoder);
        self.pending_offsets.clear();
        Ok(())
    }

    fn execute(
        &mut self,
        mem: &mut dyn Host1xMemory,
        frame_queue: &mut Host1xFrameQueue,
    ) -> Result<(), Host1xVideoError> {
        if self.active_codec.is_none() {
            let app_id = self
                .regs
                .get(usize::try_from(reg::SET_APPLICATION_ID).unwrap_or(0))
                .copied()
                .unwrap_or(0);
            if app_id != 0 {
                self.select_codec(app_id)?;
            } else {
                let ctrl_codec = self
                    .regs
                    .get(usize::try_from(reg::CONTROL_PARAMS).unwrap_or(0))
                    .copied()
                    .unwrap_or(0)
                    & 0x7;
                if ctrl_codec != 0 {
                    self.select_codec(ctrl_codec)?;
                } else {
                    return Err(Host1xVideoError::UnsupportedCodec(0));
                }
            }
        }

        let pic_info_addr = self.reg_addr(reg::PICTURE_INFO_OFFSET);
        let bitstream_addr = self.reg_addr(reg::FRAME_BITSTREAM_OFFSET);
        let vp9_prob_addr = self.reg_addr(reg::VP9_PROB_TAB_BUFFER_OFFSET);
        let mut luma_addrs = [0u64; reg::SURFACE_LUMA_COUNT];
        for (idx, dst) in luma_addrs.iter_mut().enumerate() {
            *dst = self.surface_luma_addr(idx);
        }

        let offsets = match self.active_codec.as_mut() {
            Some(ActiveCodec::H264(h264)) => h264.compose(
                pic_info_addr,
                bitstream_addr,
                &luma_addrs,
                mem,
                &mut self.bitstream_scratch,
            )?,
            Some(ActiveCodec::Vp8) => compose_vp8(
                pic_info_addr,
                bitstream_addr,
                &luma_addrs,
                mem,
                &mut self.bitstream_scratch,
            )?,
            Some(ActiveCodec::Vp9(vp9)) => vp9.compose(
                pic_info_addr,
                bitstream_addr,
                vp9_prob_addr,
                &luma_addrs,
                mem,
                &mut self.bitstream_scratch,
            )?,
            None => return Err(Host1xVideoError::UnsupportedCodec(self.codec_raw)),
        };

        if self.bitstream_scratch.is_empty() {
            return Ok(());
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if !offsets.hidden {
            if self.pending_offsets.len() >= MAX_PENDING_OFFSETS
                && let Some(&oldest_key) = self.pending_offsets.keys().next()
            {
                self.pending_offsets.remove(&oldest_key);
            }
            self.pending_offsets.insert(seq, offsets);
        }

        let Some(decoder) = self.decoder.as_mut() else {
            return Err(Host1xVideoError::DecoderUnavailable(String::from(
                "decoder not initialized",
            )));
        };

        self.pictures_scratch.clear();
        // Recoverable bitstream glitches on a single packet should not tear down an entire
        // cutscene if the decoder rejects a malformed NAL/header, matching real hardware resilience.
        if decoder
            .decode(&self.bitstream_scratch, seq, &mut self.pictures_scratch)
            .is_err()
        {
            self.pending_offsets.remove(&seq);
            return Ok(());
        }

        for pic in self.pictures_scratch.drain(..) {
            let resolved = self
                .pending_offsets
                .remove(&pic.submission_id)
                .or_else(|| {
                    let first_key = self.pending_offsets.keys().next().copied()?;
                    self.pending_offsets.remove(&first_key)
                })
                .unwrap_or(offsets);
            if resolved.hidden {
                continue;
            }
            let shared = Arc::new(pic);
            if resolved.interlaced {
                if resolved.luma != 0 {
                    frame_queue.store_frame(self.fd, resolved.luma, Arc::clone(&shared));
                }
                if resolved.luma_bottom != 0 {
                    frame_queue.store_frame(self.fd, resolved.luma_bottom, shared);
                }
            } else if resolved.luma != 0 {
                frame_queue.store_frame(self.fd, resolved.luma, shared);
            }
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    buf.get(off..off.saturating_add(2))
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map_or(0, u16::from_le_bytes)
}

#[inline]
pub(crate) fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    read_u16_le(buf, off).cast_signed()
}

#[inline]
pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off.saturating_add(4))
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_le_bytes)
}

#[inline]
pub(crate) fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    read_u32_le(buf, off).cast_signed()
}

#[inline]
pub(crate) fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    buf.get(off..off.saturating_add(8))
        .and_then(|s| <[u8; 8]>::try_from(s).ok())
        .map_or(0, u64::from_le_bytes)
}

#[inline]
fn sign_extend_u64(raw: u64, bits: u32) -> i32 {
    let shift = 64u32.saturating_sub(bits);
    let extended = ((raw << shift).cast_signed()) >> shift;
    i32::try_from(extended).unwrap_or(0)
}

#[derive(Debug, Default)]
struct H264Composer {
    is_first_frame: bool,
    initialized: bool,
}

impl H264Composer {
    #[expect(
        clippy::too_many_lines,
        reason = "writes the H.264 headers field by field in bitstream order"
    )]
    fn compose(
        &mut self,
        pic_info_addr: u64,
        bitstream_addr: u64,
        luma_addrs: &[u64; reg::SURFACE_LUMA_COUNT],
        mem: &dyn Host1xMemory,
        out: &mut Vec<u8>,
    ) -> Result<FrameOffsets, Host1xVideoError> {
        let mut raw = [0u8; H264_CONTEXT_BYTES];
        mem.read_bytes(pic_info_addr, &mut raw)?;

        let stream_len = usize::try_from(read_u32_le(&raw, 0x48)).unwrap_or(usize::MAX);
        if stream_len > MAX_NVDEC_BITSTREAM_BYTES {
            return Err(Host1xVideoError::DecodeFailed(format!(
                "H.264 stream_len {stream_len} exceeds cap"
            )));
        }

        // H264ParameterSet starts at offset 0x58.
        let p = 0x58usize;
        let log2_max_poc_lsb_minus4 = read_i32_le(&raw, p);
        let delta_poc_always_zero = read_i32_le(&raw, p.saturating_add(0x04));
        let frame_mbs_only_flag = read_i32_le(&raw, p.saturating_add(0x08));
        let pic_width_in_mbs = read_u32_le(&raw, p.saturating_add(0x0C));
        let frame_height_in_mbs = read_u32_le(&raw, p.saturating_add(0x10));
        let entropy_coding_mode_flag = read_u32_le(&raw, p.saturating_add(0x18));
        let pic_order_present_flag = read_i32_le(&raw, p.saturating_add(0x1C));
        let num_refidx_l0 = read_i32_le(&raw, p.saturating_add(0x20));
        let num_refidx_l1 = read_i32_le(&raw, p.saturating_add(0x24));
        let deblocking_filter_ctrl = read_i32_le(&raw, p.saturating_add(0x28));
        let redundant_pic_cnt = read_i32_le(&raw, p.saturating_add(0x2C));
        let transform_8x8_mode = read_u32_le(&raw, p.saturating_add(0x30));
        let luma_top_offset = u64::from(read_u32_le(&raw, p.saturating_add(0x3C))) << 8;
        let luma_bot_offset = u64::from(read_u32_le(&raw, p.saturating_add(0x40))) << 8;
        let luma_frame_offset = u64::from(read_u32_le(&raw, p.saturating_add(0x44))) << 8;

        let flags = read_u64_le(&raw, p.saturating_add(0x58));
        let mbaff_frame = (flags & 1) != 0;
        let direct_8x8_inference = ((flags >> 1) & 1) != 0;
        let weighted_pred = ((flags >> 2) & 1) != 0;
        let constrained_intra_pred = ((flags >> 3) & 1) != 0;
        let log2_max_frame_num_minus4 = ((flags >> 8) & 0xF) as u32;
        let chroma_format_idc = ((flags >> 12) & 0x3) as u32;
        let pic_order_cnt_type = ((flags >> 14) & 0x3) as u32;
        let pic_init_qp_minus26 = sign_extend_u64((flags >> 16) & 0x3F, 6);
        let chroma_qp_index_offset = sign_extend_u64((flags >> 22) & 0x1F, 5);
        let second_chroma_qp_index_offset = sign_extend_u64((flags >> 27) & 0x1F, 5);
        let weighted_bipred_idc = ((flags >> 32) & 0x3) as u32;
        let curr_pic_idx = usize::try_from((flags >> 34) & 0x7F).unwrap_or(0);
        let frame_number = (flags >> 46) & 0xFFFF;

        let qpprime_y_zero_transform_bypass = ((read_u32_le(&raw, 0x2D0) >> 1) & 1) != 0;

        let base_luma = luma_addrs.get(curr_pic_idx).copied().unwrap_or(0);
        let interlaced = luma_top_offset != 0 || luma_bot_offset != 0;
        let offsets = if interlaced {
            FrameOffsets {
                luma: base_luma.wrapping_add(luma_top_offset),
                luma_bottom: base_luma.wrapping_add(luma_bot_offset),
                interlaced: true,
                hidden: false,
            }
        } else {
            FrameOffsets {
                luma: base_luma.wrapping_add(luma_frame_offset),
                luma_bottom: 0,
                interlaced: false,
                hidden: false,
            }
        };

        let first = !self.initialized || self.is_first_frame;
        if !first && frame_number != 0 {
            out.resize(stream_len, 0);
            if stream_len > 0 {
                mem.read_bytes(bitstream_addr, out)?;
            }
            return Ok(offsets);
        }
        self.initialized = true;
        self.is_first_frame = false;

        // Synthesize Annex B SPS + PPS matching Tegra NVDEC H264DecoderContext parameters.
        let mut writer = H264BitWriter::new();
        // SPS NAL header (0x000001 0x67, High profile = 100, level 3.1 = 31)
        writer.write_u(1, 24);
        writer.write_u(0, 1);
        writer.write_u(3, 2);
        writer.write_u(7, 5);
        writer.write_u(100, 8);
        writer.write_u(0, 8);
        writer.write_u(31, 8);
        writer.write_ue(0);
        writer.write_ue(chroma_format_idc);
        if chroma_format_idc == 3 {
            writer.write_bit(false);
        }
        writer.write_ue(0);
        writer.write_ue(0);
        writer.write_bit(qpprime_y_zero_transform_bypass);
        writer.write_bit(false); // seq_scaling_matrix_present_flag
        writer.write_ue(log2_max_frame_num_minus4);
        writer.write_ue(pic_order_cnt_type);
        if pic_order_cnt_type == 0 {
            writer.write_ue(u32::try_from(log2_max_poc_lsb_minus4.max(0)).unwrap_or(0));
        } else if pic_order_cnt_type == 1 {
            writer.write_bit(delta_poc_always_zero != 0);
            writer.write_se(0);
            writer.write_se(0);
            writer.write_ue(0);
        }
        let pic_height = if frame_mbs_only_flag != 0 {
            frame_height_in_mbs
        } else {
            frame_height_in_mbs >> 1
        };
        let max_ref_active = num_refidx_l0.max(num_refidx_l1).max(0);
        let max_num_ref_frames = u32::try_from(max_ref_active)
            .unwrap_or(0)
            .saturating_add(1)
            .max(4);
        writer.write_ue(max_num_ref_frames);
        writer.write_bit(false); // gaps_in_frame_num_value_allowed_flag
        writer.write_ue(pic_width_in_mbs.saturating_sub(1));
        writer.write_ue(pic_height.saturating_sub(1));
        writer.write_bit(frame_mbs_only_flag != 0);
        if frame_mbs_only_flag == 0 {
            writer.write_bit(mbaff_frame);
        }
        writer.write_bit(direct_8x8_inference);
        writer.write_bit(false); // frame_cropping_flag
        writer.write_bit(false); // vui_parameters_present_flag
        writer.end_nal();

        // PPS NAL header (0x000001 0x68)
        writer.write_u(1, 24);
        writer.write_u(0, 1);
        writer.write_u(3, 2);
        writer.write_u(8, 5);
        writer.write_ue(0);
        writer.write_ue(0);
        writer.write_bit(entropy_coding_mode_flag != 0);
        writer.write_bit(pic_order_present_flag != 0);
        writer.write_ue(0); // num_slice_groups_minus1
        writer.write_ue(u32::try_from(num_refidx_l0.max(0)).unwrap_or(0));
        writer.write_ue(u32::try_from(num_refidx_l1.max(0)).unwrap_or(0));
        writer.write_bit(weighted_pred);
        writer.write_u(weighted_bipred_idc, 2);
        writer.write_se(pic_init_qp_minus26);
        writer.write_se(0);
        writer.write_se(chroma_qp_index_offset);
        writer.write_bit(deblocking_filter_ctrl != 0);
        writer.write_bit(constrained_intra_pred);
        writer.write_bit(redundant_pic_cnt != 0);
        writer.write_bit(transform_8x8_mode != 0);
        writer.write_bit(true); // pic_scaling_matrix_present_flag

        let scale_4x4 = raw.get(0x1C0..0x220).unwrap_or(&[]);
        for index in 0..6usize {
            writer.write_bit(true);
            writer.write_scaling_list_4x4(scale_4x4, index.saturating_mul(16));
        }
        if transform_8x8_mode != 0 {
            let scale_8x8 = raw.get(0x220..0x2A0).unwrap_or(&[]);
            for index in 0..2usize {
                writer.write_bit(true);
                writer.write_scaling_list_8x8(scale_8x8, index.saturating_mul(64));
            }
        }
        writer.write_se(second_chroma_qp_index_offset);
        writer.end_nal();

        let header = writer.into_bytes();
        let total = header.len().saturating_add(stream_len);
        out.clear();
        out.resize(total, 0);
        if let Some(dst_hdr) = out.get_mut(..header.len()) {
            dst_hdr.copy_from_slice(&header);
        }
        if stream_len > 0
            && let Some(dst_stream) = out.get_mut(header.len()..total)
        {
            mem.read_bytes(bitstream_addr, dst_stream)?;
        }
        Ok(offsets)
    }
}

fn compose_vp8(
    pic_info_addr: u64,
    bitstream_addr: u64,
    luma_addrs: &[u64; reg::SURFACE_LUMA_COUNT],
    mem: &dyn Host1xMemory,
    out: &mut Vec<u8>,
) -> Result<FrameOffsets, Host1xVideoError> {
    let mut raw = [0u8; VP8_PIC_INFO_BYTES];
    mem.read_bytes(pic_info_addr, &mut raw)?;

    let frame_width = read_u16_le(&raw, 0x38);
    let frame_height = read_u16_le(&raw, 0x3A);
    let is_key_frame = raw.get(0x3C).copied().unwrap_or(0) == 1;
    let version = raw.get(0x3D).copied().unwrap_or(0);
    let first_part_size = read_u32_le(&raw, 0x40);
    let bitstream_size = usize::try_from(read_u32_le(&raw, 0x48)).unwrap_or(usize::MAX);
    if bitstream_size > MAX_NVDEC_BITSTREAM_BYTES {
        return Err(Host1xVideoError::DecodeFailed(format!(
            "VP8 vld_buffer_size {bitstream_size} exceeds cap"
        )));
    }

    let header_size = if is_key_frame { 10usize } else { 3usize };
    let total = header_size.saturating_add(bitstream_size);
    out.clear();
    out.resize(total, 0);

    // RFC 6386 Section 9.1 uncompressed data chunk header.
    let mut b0 = u8::from(!is_key_frame);
    b0 |= (version & 7) << 1;
    b0 |= 1u8 << 4; // show_frame
    b0 |= ((first_part_size & 7) as u8) << 5;
    if let Some(hdr) = out.get_mut(..header_size) {
        if let Some(s) = hdr.get_mut(0) {
            *s = b0;
        }
        if let Some(s) = hdr.get_mut(1) {
            *s = ((first_part_size >> 3) & 0xFF) as u8;
        }
        if let Some(s) = hdr.get_mut(2) {
            *s = ((first_part_size >> 11) & 0xFF) as u8;
        }
        if is_key_frame {
            let kf_tail = [
                0x9Du8,
                0x01,
                0x2A,
                (frame_width & 0xFF) as u8,
                ((frame_width >> 8) & 0x3F) as u8,
                (frame_height & 0xFF) as u8,
                ((frame_height >> 8) & 0x3F) as u8,
            ];
            if let Some(dst) = hdr.get_mut(3..10) {
                dst.copy_from_slice(&kf_tail);
            }
        }
    }
    if bitstream_size > 0
        && let Some(dst) = out.get_mut(header_size..total)
    {
        mem.read_bytes(bitstream_addr, dst)?;
    }

    // VP8 Current surface is index 3 (Last=0, Golden=1, AltRef=2, Current=3).
    Ok(FrameOffsets {
        luma: luma_addrs.get(3).copied().unwrap_or(0),
        luma_bottom: 0,
        interlaced: false,
        hidden: false,
    })
}

/// Bitstream writer for H.264 Annex B SPS/PPS NAL units (ITU-T H.264 clause 9.1).
struct H264BitWriter {
    buffer: u8,
    bits_used: u32,
    bytes: Vec<u8>,
}

impl H264BitWriter {
    fn new() -> Self {
        Self {
            buffer: 0,
            bits_used: 0,
            bytes: Vec::with_capacity(256),
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    fn write_u(&mut self, value: u32, bit_count: u32) {
        if bit_count == 0 {
            return;
        }
        for shift in (0..bit_count).rev() {
            let bit = ((value >> shift) & 1) as u8;
            self.push_bit(bit);
        }
    }

    fn write_bit(&mut self, state: bool) {
        self.push_bit(u8::from(state));
    }

    fn write_ue(&mut self, value: u32) {
        let plus_one = value.saturating_add(1);
        let size = 32u32.saturating_sub(plus_one.leading_zeros());
        self.write_u(1, size);
        let suffix_bits = size.saturating_sub(1);
        let base = (1u32 << suffix_bits).saturating_sub(1);
        self.write_u(value.saturating_sub(base), suffix_bits);
    }

    fn write_se(&mut self, value: i32) {
        let coded = if value <= 0 {
            value.unsigned_abs().saturating_mul(2)
        } else {
            value.unsigned_abs().saturating_mul(2).saturating_sub(1)
        };
        self.write_ue(coded);
    }

    fn end_nal(&mut self) {
        self.write_bit(true);
        self.flush();
    }

    fn write_scaling_list_4x4(&mut self, list: &[u8], start: usize) {
        const SCAN_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
        let mut last_scale = 8i32;
        for &scan_idx in &SCAN_4X4 {
            let val = i32::from(
                list.get(start.saturating_add(scan_idx))
                    .copied()
                    .unwrap_or(16),
            );
            self.write_se(val.saturating_sub(last_scale));
            last_scale = val;
        }
    }

    fn write_scaling_list_8x8(&mut self, list: &[u8], start: usize) {
        const SCAN_8X8: [usize; 64] = [
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37,
            44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
        ];
        let mut last_scale = 8i32;
        for &scan_idx in &SCAN_8X8 {
            let val = i32::from(
                list.get(start.saturating_add(scan_idx))
                    .copied()
                    .unwrap_or(16),
            );
            self.write_se(val.saturating_sub(last_scale));
            last_scale = val;
        }
    }

    #[inline]
    fn push_bit(&mut self, bit: u8) {
        let shift = 7u32.saturating_sub(self.bits_used);
        self.buffer |= (bit & 1) << shift;
        self.bits_used = self.bits_used.saturating_add(1);
        if self.bits_used == 8 {
            self.flush();
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.bits_used == 0 {
            return;
        }
        self.bytes.push(self.buffer);
        self.buffer = 0;
        self.bits_used = 0;
    }
}
