//! Horizon OS `hwopus` hardware Opus decoder service (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/audio/hardware_opus_decoder_manager.cpp`,
//! `hardware_opus_decoder.cpp`, `errors.h`, and `audio_core/opus/{decoder_manager.cpp, decoder.cpp, parameters.h}`.
//! Provides pure-Rust validated work-buffer sizing, big-endian `OpusPacketHeader` framing
//! validation, and clean zero-PCM silence fallback with a diagnostic counter.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

const ERROR_MODULE_HWOPUS: u32 = 111;

const fn hwopus_err(desc: u32) -> ResultCode {
    ResultCode::from_raw((desc << 9) | ERROR_MODULE_HWOPUS)
}

/// Horizon OS `hwopus` result code: buffer too small (`module = 111, desc = 3`).
pub const HWOPUS_BUFFER_TOO_SMALL: ResultCode = hwopus_err(3);
/// Horizon OS `hwopus` result code: input data too small (`module = 111, desc = 8`).
pub const HWOPUS_INPUT_DATA_TOO_SMALL: ResultCode = hwopus_err(8);
/// Horizon OS `hwopus` result code: invalid sample rate (`module = 111, desc = 1001`).
pub const HWOPUS_INVALID_SAMPLE_RATE: ResultCode = hwopus_err(1001);
/// Horizon OS `hwopus` result code: invalid channel count (`module = 111, desc = 1002`).
pub const HWOPUS_INVALID_CHANNEL_COUNT: ResultCode = hwopus_err(1002);

/// Maximum multi-stream Opus channel/stream count (`255`).
pub const OPUS_STREAM_COUNT_MAX: u32 = 255;
/// Byte size of `OpusParameters` (`sample_rate: u32, channel_count: u32`).
pub const OPUS_PARAMETERS_SIZE: usize = 0x8;
/// Byte size of `OpusParametersEx`.
pub const OPUS_PARAMETERS_EX_SIZE: usize = 0x10;
/// Byte size of `OpusMultiStreamParameters`.
pub const OPUS_MULTI_STREAM_PARAMETERS_SIZE: usize = 0x110;
/// Byte size of `OpusMultiStreamParametersEx`.
pub const OPUS_MULTI_STREAM_PARAMETERS_EX_SIZE: usize = 0x118;
/// Byte size of `OpusPacketHeader` (`size: u32, final_range: u32`, big-endian).
pub const OPUS_PACKET_HEADER_SIZE: usize = 0x8;
/// Default 20ms frame sample count at 48 kHz (`960`).
pub const OPUS_DEFAULT_FRAME_SAMPLES_48KHZ: u32 = 960;

/// Shared per-session `hwopus` diagnostic state.
#[derive(Debug, Default)]
pub struct HwOpusState {
    /// Number of decoder sessions opened.
    pub decoders_opened: u64,
    /// Number of packets decoded (silence fallback).
    pub packets_decoded: Arc<AtomicU64>,
    /// Number of silence PCM frames emitted.
    pub silence_frames_emitted: Arc<AtomicU64>,
}

impl HwOpusState {
    /// Creates a zeroed [`HwOpusState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Static command table for `hwopus` (`IHardwareOpusDecoderManager`).
pub const HWOPUS_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenHardwareOpusDecoder",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetWorkBufferSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "OpenHardwareOpusDecoderForMultiStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetWorkBufferSizeForMultiStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "OpenHardwareOpusDecoderEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetWorkBufferSizeEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "OpenHardwareOpusDecoderForMultiStreamEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GetWorkBufferSizeForMultiStreamEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "GetWorkBufferSizeExEx",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetWorkBufferSizeForMultiStreamExEx",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `IHardwareOpusDecoder`.
pub const HWOPUS_DECODER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "DecodeInterleavedOld",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetContext",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "DecodeInterleavedForMultiStreamOld",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetContextForMultiStream",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "DecodeInterleavedWithPerfOld",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "DecodeInterleavedForMultiStreamWithPerfOld",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "DecodeInterleavedWithPerfAndResetOld",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "DecodeInterleavedForMultiStreamWithPerfAndResetOld",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "DecodeInterleaved",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "DecodeInterleavedForMultiStream",
        status: ServiceCmdStatus::StubOk,
    },
];

const fn is_valid_sample_rate(sample_rate: u32) -> bool {
    matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
}

const fn align_up_u32(val: u32, align: u32) -> u32 {
    let Some(rem) = val.checked_rem(align) else {
        return val;
    };
    if rem == 0 {
        val
    } else if let Some(pad) = align.checked_sub(rem) {
        val.saturating_add(pad)
    } else {
        val
    }
}

/// Validates single-stream parameters and computes the required work-buffer size.
pub fn compute_work_buffer_size(
    sample_rate: u32,
    channel_count: u32,
    use_large_frame_size: bool,
) -> Result<u32, ResultCode> {
    if channel_count != 1 && channel_count != 2 {
        return Err(HWOPUS_INVALID_CHANNEL_COUNT);
    }
    if !is_valid_sample_rate(sample_rate) {
        return Err(HWOPUS_INVALID_SAMPLE_RATE);
    }
    let base: u32 = if channel_count == 1 { 0x4800 } else { 0x7400 };
    let frame_size: u32 = if use_large_frame_size { 5760 } else { 1920 };
    let div = 48_000_u32.checked_div(sample_rate).unwrap_or(1).max(1);
    let scaled = frame_size
        .saturating_mul(channel_count)
        .checked_div(div)
        .unwrap_or(0);
    let pcm_bytes = align_up_u32(scaled, 64);
    Ok(base.saturating_add(pcm_bytes).saturating_add(0x600))
}

/// Validates multi-stream parameters and computes the required work-buffer size.
pub fn compute_multi_stream_work_buffer_size(
    sample_rate: u32,
    channel_count: u32,
    total_stream_count: u32,
    stereo_stream_count: u32,
    use_large_frame_size: bool,
) -> Result<u32, ResultCode> {
    if channel_count == 0 || channel_count > OPUS_STREAM_COUNT_MAX {
        return Err(HWOPUS_INVALID_CHANNEL_COUNT);
    }
    if !is_valid_sample_rate(sample_rate) {
        return Err(HWOPUS_INVALID_SAMPLE_RATE);
    }
    if total_stream_count == 0
        || stereo_stream_count > total_stream_count
        || total_stream_count.saturating_add(stereo_stream_count) > channel_count
    {
        return Err(HWOPUS_INVALID_SAMPLE_RATE);
    }
    let mono_streams = total_stream_count.saturating_sub(stereo_stream_count);
    let decoder_state = stereo_stream_count
        .saturating_mul(0x7400)
        .saturating_add(mono_streams.saturating_mul(0x4800))
        .saturating_add(0x1000);
    let in_buf = align_up_u32(1500_u32.saturating_mul(total_stream_count), 64);
    let frame_size: u32 = if use_large_frame_size { 5760 } else { 1920 };
    let div = 48_000_u32.checked_div(sample_rate).unwrap_or(1).max(1);
    let scaled = frame_size
        .saturating_mul(channel_count)
        .checked_div(div)
        .unwrap_or(0);
    let pcm_bytes = align_up_u32(scaled, 64);
    Ok(decoder_state
        .saturating_add(in_buf)
        .saturating_add(pcm_bytes))
}

fn read_u32_le(slice: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let bytes = slice.get(off..end)?;
    Some(u32::from_le_bytes([
        *bytes.first()?,
        *bytes.get(1)?,
        *bytes.get(2)?,
        *bytes.get(3)?,
    ]))
}

/// Horizon OS `hwopus` (`IHardwareOpusDecoderManager`).
#[derive(Debug)]
pub struct HardwareOpusDecoderManager {
    state: Arc<Mutex<HwOpusState>>,
}

impl Default for HardwareOpusDecoderManager {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareOpusDecoderManager {
    /// Creates a new `hwopus` manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(HwOpusState::new())),
        }
    }

    /// Creates a new `hwopus` manager sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<HwOpusState>>) -> Self {
        Self { state }
    }

    fn open_single(&self, req: &IpcRequest<'_>, is_ex: bool) -> IpcResponse {
        let min_len = if is_ex {
            OPUS_PARAMETERS_EX_SIZE
        } else {
            OPUS_PARAMETERS_SIZE
        };
        if req.raw_in.len() < min_len {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let (Some(sample_rate), Some(channel_count)) =
            (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let use_large = if is_ex {
            req.raw_in.get(8).copied().unwrap_or(0) != 0
        } else {
            false
        };
        if let Err(rc) = compute_work_buffer_size(sample_rate, channel_count, use_large) {
            return IpcResponse::err(rc);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.decoders_opened = guard.decoders_opened.saturating_add(1);
        let packets_decoded = Arc::clone(&guard.packets_decoded);
        let silence_frames_emitted = Arc::clone(&guard.silence_frames_emitted);
        drop(guard);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(HardwareOpusDecoder::new(
                sample_rate,
                channel_count,
                packets_decoded,
                silence_frames_emitted,
            )))],
            always_move_handles: false,
        }
    }

    fn open_multi(&self, req: &IpcRequest<'_>, is_ex: bool) -> IpcResponse {
        let Some(params) = req.buffers_x.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let min_len = if is_ex {
            OPUS_MULTI_STREAM_PARAMETERS_EX_SIZE
        } else {
            OPUS_MULTI_STREAM_PARAMETERS_SIZE
        };
        if params.len() < min_len {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let (Some(sample_rate), Some(channel_count), Some(total_streams), Some(stereo_streams)) = (
            read_u32_le(params, 0),
            read_u32_le(params, 4),
            read_u32_le(params, 8),
            read_u32_le(params, 12),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let use_large = if is_ex {
            params.get(16).copied().unwrap_or(0) != 0
        } else {
            false
        };
        if let Err(rc) = compute_multi_stream_work_buffer_size(
            sample_rate,
            channel_count,
            total_streams,
            stereo_streams,
            use_large,
        ) {
            return IpcResponse::err(rc);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.decoders_opened = guard.decoders_opened.saturating_add(1);
        let packets_decoded = Arc::clone(&guard.packets_decoded);
        let silence_frames_emitted = Arc::clone(&guard.silence_frames_emitted);
        drop(guard);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(HardwareOpusDecoder::new(
                sample_rate,
                channel_count,
                packets_decoded,
                silence_frames_emitted,
            )))],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for HardwareOpusDecoderManager {
    fn service_name(&self) -> &'static str {
        "hwopus"
    }

    fn interface_name(&self) -> &'static str {
        "nn::codec::detail::IHardwareOpusDecoderManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HWOPUS_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.open_single(req, false),
            1 => {
                if req.raw_in.len() < OPUS_PARAMETERS_SIZE {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let (Some(sr), Some(ch)) = (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match compute_work_buffer_size(sr, ch, false) {
                    Ok(sz) => IpcResponse::ok_raw(sz.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            2 => self.open_multi(req, false),
            3 => {
                let Some(params) = req.buffers_x.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if params.len() < OPUS_MULTI_STREAM_PARAMETERS_SIZE {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let (Some(sr), Some(ch), Some(tot), Some(st)) = (
                    read_u32_le(params, 0),
                    read_u32_le(params, 4),
                    read_u32_le(params, 8),
                    read_u32_le(params, 12),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match compute_multi_stream_work_buffer_size(sr, ch, tot, st, false) {
                    Ok(sz) => IpcResponse::ok_raw(sz.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            4 => self.open_single(req, true),
            5 | 8 => {
                if req.raw_in.len() < OPUS_PARAMETERS_EX_SIZE {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let (Some(sr), Some(ch)) = (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let large = req.raw_in.get(8).copied().unwrap_or(0) != 0;
                match compute_work_buffer_size(sr, ch, large) {
                    Ok(sz) => IpcResponse::ok_raw(sz.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            6 => self.open_multi(req, true),
            7 | 9 => {
                let Some(params) = req.buffers_x.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if params.len() < OPUS_MULTI_STREAM_PARAMETERS_EX_SIZE {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let (Some(sr), Some(ch), Some(tot), Some(st)) = (
                    read_u32_le(params, 0),
                    read_u32_le(params, 4),
                    read_u32_le(params, 8),
                    read_u32_le(params, 12),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let large = params.get(16).copied().unwrap_or(0) != 0;
                match compute_multi_stream_work_buffer_size(sr, ch, tot, st, large) {
                    Ok(sz) => IpcResponse::ok_raw(sz.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `nn::codec::detail::IHardwareOpusDecoder` silence-fallback decoder.
#[derive(Debug)]
pub struct HardwareOpusDecoder {
    sample_rate: u32,
    channel_count: u32,
    packets_decoded: Arc<AtomicU64>,
    silence_frames_emitted: Arc<AtomicU64>,
}

impl HardwareOpusDecoder {
    /// Creates a new `IHardwareOpusDecoder`.
    #[must_use]
    pub const fn new(
        sample_rate: u32,
        channel_count: u32,
        packets_decoded: Arc<AtomicU64>,
        silence_frames_emitted: Arc<AtomicU64>,
    ) -> Self {
        Self {
            sample_rate,
            channel_count,
            packets_decoded,
            silence_frames_emitted,
        }
    }

    /// Parses an RFC 6716 Opus packet TOC header and returns total decoded samples at `sample_rate`.
    fn parse_packet_sample_count(&self, packet: &[u8]) -> Result<u32, ResultCode> {
        let Some(&toc) = packet.first() else {
            return Err(HWOPUS_INPUT_DATA_TOO_SMALL);
        };
        let config = toc >> 3;
        let code = toc & 0x03;

        let frame_48k: u32 = match config {
            // SILK-only (0..=11): 10ms, 20ms, 40ms, 60ms repeating every 4.
            0..=11 => match config & 0x03 {
                0 => 480,
                1 => 960,
                2 => 1920,
                _ => 2880,
            },
            // Hybrid (12..=15): 10ms, 20ms alternating.
            12..=15 => {
                if (config & 0x01) == 0 {
                    480
                } else {
                    960
                }
            }
            // CELT-only (16..=31): 2.5ms, 5ms, 10ms, 20ms repeating every 4.
            _ => match config & 0x03 {
                0 => 120,
                1 => 240,
                2 => 480,
                _ => 960,
            },
        };

        let frame_count: u32 = match code {
            0 => 1,
            1 | 2 => 2,
            _ => {
                let Some(&count_byte) = packet.get(1) else {
                    return Err(HWOPUS_INPUT_DATA_TOO_SMALL);
                };
                let count = u32::from(count_byte & 0x3F);
                if !(1..=48).contains(&count) {
                    return Err(HWOPUS_INPUT_DATA_TOO_SMALL);
                }
                count
            }
        };

        // RFC 6716 §3.2.5: maximum packet duration is 120 ms (5760 samples at 48 kHz).
        if frame_48k.saturating_mul(frame_count) > 5_760 {
            return Err(HWOPUS_INPUT_DATA_TOO_SMALL);
        }

        let frame_samples = frame_48k
            .saturating_mul(self.sample_rate)
            .checked_div(48_000)
            .unwrap_or(0);
        Ok(frame_samples.saturating_mul(frame_count))
    }

    fn decode_silence(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        with_perf: bool,
    ) -> IpcResponse {
        let Some(input) = req.buffers_a.first() else {
            return IpcResponse::err(HWOPUS_INPUT_DATA_TOO_SMALL);
        };
        let Some(hdr_bytes) = input.get(..4) else {
            return IpcResponse::err(HWOPUS_INPUT_DATA_TOO_SMALL);
        };
        if input.len() <= OPUS_PACKET_HEADER_SIZE {
            return IpcResponse::err(HWOPUS_INPUT_DATA_TOO_SMALL);
        }
        let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) = (
            hdr_bytes.first(),
            hdr_bytes.get(1),
            hdr_bytes.get(2),
            hdr_bytes.get(3),
        ) else {
            return IpcResponse::err(HWOPUS_INPUT_DATA_TOO_SMALL);
        };
        // OpusPacketHeader is big-endian { u32 size; u32 final_range; }.
        let pkt_size = u32::from_be_bytes([b0, b1, b2, b3]);
        let Some(total_read) = OPUS_PACKET_HEADER_SIZE.checked_add(pkt_size as usize) else {
            return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
        };
        let Some(packet) = input.get(OPUS_PACKET_HEADER_SIZE..total_read) else {
            return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
        };

        let total_samples = match self.parse_packet_sample_count(packet) {
            Ok(samples) => samples,
            Err(rc) => return IpcResponse::err(rc),
        };
        let out_cap = req.buffer_b_lens.first().copied().unwrap_or(0);
        let bytes_per_sample_frame = (self.channel_count as usize).saturating_mul(2);
        let Some(pcm_bytes) = (total_samples as usize).checked_mul(bytes_per_sample_frame) else {
            return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
        };
        if pcm_bytes > crate::ipc::MAX_BUFFER_COPY_BYTES_PER_DESC {
            return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
        }
        if out_cap < pcm_bytes {
            return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
        }
        let read_u32 = u32::try_from(total_read).unwrap_or(u32::MAX);

        // Relaxed ordering: diagnostic counters only, never used for cross-thread synchronization.
        self.packets_decoded.fetch_add(1, Ordering::Relaxed);
        self.silence_frames_emitted
            .fetch_add(u64::from(total_samples), Ordering::Relaxed);

        ctx.record_stub_ok(self.interface_name(), req.cmd_id);

        let mut raw_out = Vec::with_capacity(if with_perf { 16 } else { 8 });
        raw_out.extend_from_slice(&read_u32.to_le_bytes());
        raw_out.extend_from_slice(&total_samples.to_le_bytes());
        if with_perf {
            raw_out.extend_from_slice(&0_u64.to_le_bytes());
        }

        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: if req.buffer_b_lens.is_empty() {
                Vec::new()
            } else {
                vec![(0, vec![0_u8; pcm_bytes])]
            },
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for HardwareOpusDecoder {
    fn service_name(&self) -> &'static str {
        "hwopus"
    }

    fn interface_name(&self) -> &'static str {
        "nn::codec::detail::IHardwareOpusDecoder"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HWOPUS_DECODER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 2 => self.decode_silence(ctx, req, false),
            1 | 3 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok()
            }
            4..=9 => self.decode_silence(ctx, req, true),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::IpcRouter;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorX};
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, BUF_X0_VA, MockGuestMem, build_cmif_req, make_kernel,
        open_direct_session, resolve_move_session, send_cmif,
    };

    #[test]
    fn hwopus_work_buffer_and_silence_decode_roundtrip() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(HwOpusState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("hwopus", move || {
                Box::new(HardwareOpusDecoderManager::with_state(Arc::clone(
                    &state_ref,
                )))
            })
            .unwrap();
        let (_gh, mgr) = open_direct_session(&mut kernel, &mut router, "hwopus");
        let mut mem = MockGuestMem::new();

        let mut params = Vec::new();
        params.extend_from_slice(&48_000_u32.to_le_bytes());
        params.extend_from_slice(&2_u32.to_le_bytes());
        let sz_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &params),
        );
        assert_eq!(sz_resp.result, ResultCode::SUCCESS);
        let work_sz = u32::from_le_bytes(sz_resp.raw_out.get(..4).unwrap().try_into().unwrap());
        assert!(work_sz > 0x7400);

        let mut bad_ch = Vec::new();
        bad_ch.extend_from_slice(&48_000_u32.to_le_bytes());
        bad_ch.extend_from_slice(&3_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &bad_ch),
            )
            .result,
            HWOPUS_INVALID_CHANNEL_COUNT
        );

        let dec_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &params),
        );
        assert_eq!(dec_resp.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().unwrap().decoders_opened, 1);
        let dec_sess = resolve_move_session(&kernel, *dec_resp.move_handles.first().unwrap());

        // Bad Opus header (too small) -> HWOPUS_INPUT_DATA_TOO_SMALL.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dec_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 8, &[0]),
            )
            .result,
            HWOPUS_INPUT_DATA_TOO_SMALL
        );

        // Truncated packet (header claims 100 bytes, buffer has 12) -> HWOPUS_BUFFER_TOO_SMALL.
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&100_u32.to_be_bytes());
        trunc.extend_from_slice(&0_u32.to_be_bytes());
        trunc.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        mem.write_raw(BUF_A0_VA, &trunc);
        let a_trunc = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(trunc.len()).unwrap(),
            flags: 0,
        }];
        let b0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 4096,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dec_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &a_trunc, &b0, &[], 8, &[0]),
            )
            .result,
            HWOPUS_BUFFER_TOO_SMALL
        );

        // Valid big-endian OpusPacketHeader (size = 4, TOC = 0xF8 -> CELT 20ms = 960 samples).
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&4_u32.to_be_bytes());
        pkt.extend_from_slice(&0_u32.to_be_bytes());
        pkt.extend_from_slice(&[0xF8, 0xBB, 0xCC, 0xDD]);
        mem.write_raw(BUF_A0_VA, &pkt);
        let a0 = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(pkt.len()).unwrap(),
            flags: 0,
        }];
        let dec = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dec_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &a0, &b0, &[], 8, &[0]),
        );
        assert_eq!(dec.result, ResultCode::SUCCESS);
        let bytes_read = u32::from_le_bytes(dec.raw_out.get(0..4).unwrap().try_into().unwrap());
        let samples = u32::from_le_bytes(dec.raw_out.get(4..8).unwrap().try_into().unwrap());
        assert_eq!(bytes_read, u32::try_from(pkt.len()).unwrap());
        assert_eq!(samples, OPUS_DEFAULT_FRAME_SAMPLES_48KHZ);
        assert_eq!(
            state
                .lock()
                .unwrap()
                .packets_decoded
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            state
                .lock()
                .unwrap()
                .silence_frames_emitted
                .load(Ordering::Relaxed),
            u64::from(OPUS_DEFAULT_FRAME_SAMPLES_48KHZ)
        );
    }

    #[test]
    fn hwopus_multistream_work_buffer_and_open() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(HwOpusState::new()));
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("hwopus", move || {
                Box::new(HardwareOpusDecoderManager::with_state(Arc::clone(
                    &state_ref,
                )))
            })
            .unwrap();
        let (_gh, mgr) = open_direct_session(&mut kernel, &mut router, "hwopus");
        let mut mem = MockGuestMem::new();

        let mut ms_params = vec![0_u8; OPUS_MULTI_STREAM_PARAMETERS_SIZE];
        ms_params
            .get_mut(0..4)
            .unwrap()
            .copy_from_slice(&48_000_u32.to_le_bytes());
        ms_params
            .get_mut(4..8)
            .unwrap()
            .copy_from_slice(&6_u32.to_le_bytes());
        ms_params
            .get_mut(8..12)
            .unwrap()
            .copy_from_slice(&4_u32.to_le_bytes());
        ms_params
            .get_mut(12..16)
            .unwrap()
            .copy_from_slice(&2_u32.to_le_bytes());
        mem.write_raw(BUF_X0_VA, &ms_params);

        let x0 = [BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(OPUS_MULTI_STREAM_PARAMETERS_SIZE).unwrap(),
        }];
        let ms_sz = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &x0, &[], &[], &[], 3, &[]),
        );
        assert_eq!(ms_sz.result, ResultCode::SUCCESS);
        let sz = u32::from_le_bytes(ms_sz.raw_out.get(..4).unwrap().try_into().unwrap());
        assert!(sz > 0x1_0000);

        let ms_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &x0, &[], &[], &[], 2, &[]),
        );
        assert_eq!(ms_open.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().unwrap().decoders_opened, 1);
    }

    #[test]
    fn hwopus_rfc6716_toc_sample_counts_and_buffer_too_small() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hwopus", || Box::new(HardwareOpusDecoderManager::new()))
            .unwrap();
        let (_gh, mgr) = open_direct_session(&mut kernel, &mut router, "hwopus");
        let mut mem = MockGuestMem::new();

        let mut params = Vec::new();
        params.extend_from_slice(&48_000_u32.to_le_bytes());
        params.extend_from_slice(&2_u32.to_le_bytes());
        let dec_mh = *send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &params),
        )
        .move_handles
        .first()
        .unwrap();
        let dec_sess = resolve_move_session(&kernel, dec_mh);

        let cases: &[(&[u8], u32)] = &[
            (&[0x80], 120),        // config 16 (CELT 2.5ms), code 0
            (&[0x88], 240),        // config 17 (CELT 5ms), code 0
            (&[0x00], 480),        // config 0 (SILK 10ms), code 0
            (&[0x08], 960),        // config 1 (SILK 20ms), code 0
            (&[0x18], 2880),       // config 3 (SILK 60ms), code 0
            (&[0x03, 0x04], 1920), // config 0 (SILK 10ms), code 3, 4 frames
        ];

        for (payload, expected_samples) in cases {
            let mut pkt = Vec::new();
            pkt.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_be_bytes());
            pkt.extend_from_slice(&0_u32.to_be_bytes());
            pkt.extend_from_slice(payload);
            mem.write_raw(BUF_A0_VA, &pkt);
            let a0 = [BufferDescriptorABW {
                address: BUF_A0_VA,
                size: u64::try_from(pkt.len()).unwrap(),
                flags: 0,
            }];
            let b0 = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 16_384,
                flags: 0,
            }];
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dec_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &a0, &b0, &[], 8, &[0]),
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            let samples = u32::from_le_bytes(resp.raw_out.get(4..8).unwrap().try_into().unwrap());
            assert_eq!(samples, *expected_samples);
        }

        // 2880 samples * 2 ch * 2 bytes = 11520 bytes; 4096-byte output buffer must fail.
        let mut big_pkt = Vec::new();
        big_pkt.extend_from_slice(&1_u32.to_be_bytes());
        big_pkt.extend_from_slice(&0_u32.to_be_bytes());
        big_pkt.push(0x18);
        mem.write_raw(BUF_A0_VA, &big_pkt);
        let a0 = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(big_pkt.len()).unwrap(),
            flags: 0,
        }];
        let small_b0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 4096,
            flags: 0,
        }];
        let err_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dec_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &a0, &small_b0, &[], 8, &[0]),
        );
        assert_eq!(err_resp.result, HWOPUS_BUFFER_TOO_SMALL);

        // RFC 6716 §3.2.5: >120 ms packet (config 3 = 60 ms * 3 frames = 180 ms > 5760) must fail.
        let mut over_120ms = Vec::new();
        over_120ms.extend_from_slice(&2_u32.to_be_bytes());
        over_120ms.extend_from_slice(&0_u32.to_be_bytes());
        over_120ms.extend_from_slice(&[0x1B, 0x03]);
        mem.write_raw(BUF_A0_VA, &over_120ms);
        let a_over = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(over_120ms.len()).unwrap(),
            flags: 0,
        }];
        let b_big = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 65_536,
            flags: 0,
        }];
        let over_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dec_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &a_over, &b_big, &[], 8, &[0]),
        );
        assert_eq!(over_resp.result, HWOPUS_INPUT_DATA_TOO_SMALL);
    }
}
