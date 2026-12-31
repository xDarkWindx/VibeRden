//! Horizon OS `hwopus` hardware Opus decoder service (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/audio/hardware_opus_decoder_manager.cpp`,
//! `hardware_opus_decoder.cpp`, `errors.h`, and `audio_core/opus/{decoder_manager.cpp, decoder.cpp, parameters.h}`.
//! Provides pure-Rust validated work-buffer sizing, big-endian `OpusPacketHeader` framing
//! validation, pluggable real Opus decoding via [`HwOpusBackend`], and clean zero-PCM silence
//! fallback when built without an Opus backend.

use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use viberden_state::{SaveState, StateError, StateReader, StateWriter};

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
/// Horizon OS `hwopus` result code: corrupted/invalid Opus packet (`module = 111, desc = 1005`).
pub const HWOPUS_INVALID_DATA: ResultCode = hwopus_err(1005);

/// Horizon OS `hwopus` result code: every decoder is in use (`module = 111, desc = 385`).
pub const HWOPUS_OUT_OF_DECODERS: ResultCode = hwopus_err(385);

/// Decoders that can be open at once on the console, single and multi-stream together.
const MAX_OPEN_DECODERS: usize = 24;

/// Maximum RFC 6716 Opus packet duration in 48 kHz frames (`120 ms`).
const OPUS_MAX_PACKET_FRAMES_48KHZ: usize = 5_760;

/// Stateful Opus decoder instance owned by a single `IHardwareOpusDecoder` session.
pub trait HwOpusDecoderInstance: Send + fmt::Debug {
    /// Decodes one raw RFC 6716 Opus packet into interleaved signed 16-bit PCM in `out_pcm`,
    /// returning the number of decoded frames per channel.
    fn decode_i16(
        &mut self,
        packet: &[u8],
        reset: bool,
        out_pcm: &mut [i16],
    ) -> Result<u32, ResultCode>;
}

/// Session-level host Opus decoding backend (Layer 2 bridge injected by the CLI/runtime).
pub trait HwOpusBackend: Send + Sync + fmt::Debug {
    /// Opens a single-stream (1 or 2 channel) Opus decoder.
    fn open_single(
        &self,
        sample_rate: u32,
        channel_count: u32,
    ) -> Result<Box<dyn HwOpusDecoderInstance>, ResultCode>;

    /// Opens a multi-stream Opus decoder using the caller channel mapping (`len >= channel_count`).
    fn open_multi(
        &self,
        sample_rate: u32,
        channel_count: u32,
        total_streams: u32,
        stereo_streams: u32,
        mapping: &[u8],
    ) -> Result<Box<dyn HwOpusDecoderInstance>, ResultCode>;
}

/// Point-in-time snapshot of `hwopus` session telemetry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HwOpusDiagnostics {
    /// Number of decoder sessions opened.
    pub decoders_opened: u64,
    /// Number of packets processed (real + silence fallback).
    pub packets_decoded: u64,
    /// Number of PCM frames decoded by a real [`HwOpusBackend`].
    pub real_frames_decoded: u64,
    /// Number of silence PCM frames emitted when no backend was attached.
    pub silence_frames_emitted: u64,
    /// Number of packets rejected by the backend decoder.
    pub decode_errors: u64,
    /// Peak absolute decoded PCM16 sample across all real decoded packets (`0..=32768`).
    pub peak_abs_sample: u32,
}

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

/// Shared per-session `hwopus` diagnostic and backend state.
#[derive(Debug, Default, viberden_state::SaveState)]
#[state(in_place)]
pub struct HwOpusState {
    /// Number of decoder sessions opened.
    pub decoders_opened: u64,
    /// Number of packets decoded (real + silence fallback).
    pub packets_decoded: Arc<AtomicU64>,
    /// Number of PCM frames decoded by a real [`HwOpusBackend`].
    pub real_frames_decoded: Arc<AtomicU64>,
    /// Number of silence PCM frames emitted (when no backend is attached).
    pub silence_frames_emitted: Arc<AtomicU64>,
    /// Number of packet decode failures reported by the backend.
    pub decode_errors: Arc<AtomicU64>,
    /// Peak absolute decoded PCM16 sample across all real decoded packets (`0..=32768`).
    pub peak_abs_sample: Arc<AtomicU32>,
    /// Optional real Opus decoder backend (e.g., `FFmpeg` `ff_opus_decoder`).
    #[state(skip, reason = "the decoder of the program")]
    backend: Option<Arc<dyn HwOpusBackend>>,
    /// Shared with every open decoder, so the references besides this one count them.
    decoder_slots: Arc<()>,
}

impl HwOpusState {
    /// Creates a zeroed [`HwOpusState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes a decoder until the returned slot is dropped. Returns `None` when all are in use.
    fn take_decoder_slot(&self) -> Option<Arc<()>> {
        let open = Arc::strong_count(&self.decoder_slots).saturating_sub(1);
        (open < MAX_OPEN_DECODERS).then(|| Arc::clone(&self.decoder_slots))
    }

    pub(crate) fn backend(&self) -> Option<Arc<dyn HwOpusBackend>> {
        self.backend.clone()
    }

    /// Attaches a real Opus decoding backend for all subsequently opened decoders.
    pub fn set_backend(&mut self, backend: Arc<dyn HwOpusBackend>) {
        self.backend = Some(backend);
    }

    /// Returns whether a real Opus decoding backend is attached.
    #[must_use]
    pub fn has_backend(&self) -> bool {
        self.backend.is_some()
    }

    /// Captures a point-in-time [`HwOpusDiagnostics`] snapshot.
    #[must_use]
    pub fn diagnostics(&self) -> HwOpusDiagnostics {
        HwOpusDiagnostics {
            decoders_opened: self.decoders_opened,
            packets_decoded: self.packets_decoded.load(Ordering::Relaxed),
            real_frames_decoded: self.real_frames_decoded.load(Ordering::Relaxed),
            silence_frames_emitted: self.silence_frames_emitted.load(Ordering::Relaxed),
            decode_errors: self.decode_errors.load(Ordering::Relaxed),
            peak_abs_sample: self.peak_abs_sample.load(Ordering::Relaxed),
        }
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
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetContext",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "DecodeInterleavedForMultiStreamOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetContextForMultiStream",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "DecodeInterleavedWithPerfOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "DecodeInterleavedForMultiStreamWithPerfOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "DecodeInterleavedWithPerfAndResetOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "DecodeInterleavedForMultiStreamWithPerfAndResetOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "DecodeInterleaved",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "DecodeInterleavedForMultiStream",
        status: ServiceCmdStatus::Implemented,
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
#[derive(Debug, viberden_state::SaveState)]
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
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(slot) = guard.take_decoder_slot() else {
            return IpcResponse::err(HWOPUS_OUT_OF_DECODERS);
        };
        let backend = guard.backend.clone();
        let packets_decoded = Arc::clone(&guard.packets_decoded);
        let real_frames_decoded = Arc::clone(&guard.real_frames_decoded);
        let silence_frames_emitted = Arc::clone(&guard.silence_frames_emitted);
        let decode_errors = Arc::clone(&guard.decode_errors);
        let peak_abs_sample = Arc::clone(&guard.peak_abs_sample);
        drop(guard);

        let decoder = match backend {
            Some(b) => match OpenDecoder::open(&*b, sample_rate, channel_count, None) {
                Ok(dec) => Some(dec),
                Err(rc) => return IpcResponse::err(rc),
            },
            None => None,
        };
        if let Ok(mut guard) = self.state.lock() {
            guard.decoders_opened = guard.decoders_opened.saturating_add(1);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(
                HardwareOpusDecoder::with_backend(
                    sample_rate,
                    channel_count,
                    packets_decoded,
                    real_frames_decoded,
                    silence_frames_emitted,
                    decode_errors,
                    peak_abs_sample,
                    decoder,
                )
                .holding(slot),
            ))],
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
        let map_off = if is_ex { 0x18_usize } else { 0x10_usize };
        let ch_usize = usize::try_from(channel_count).unwrap_or(0);
        let Some(map_end) = map_off.checked_add(ch_usize) else {
            return IpcResponse::err(HWOPUS_INVALID_CHANNEL_COUNT);
        };
        let Some(mapping) = params.get(map_off..map_end) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(slot) = guard.take_decoder_slot() else {
            return IpcResponse::err(HWOPUS_OUT_OF_DECODERS);
        };
        let backend = guard.backend.clone();
        let packets_decoded = Arc::clone(&guard.packets_decoded);
        let real_frames_decoded = Arc::clone(&guard.real_frames_decoded);
        let silence_frames_emitted = Arc::clone(&guard.silence_frames_emitted);
        let decode_errors = Arc::clone(&guard.decode_errors);
        let peak_abs_sample = Arc::clone(&guard.peak_abs_sample);
        drop(guard);

        let decoder = match backend {
            Some(b) => match OpenDecoder::open(
                &*b,
                sample_rate,
                channel_count,
                Some(OpusStreams {
                    total: total_streams,
                    stereo: stereo_streams,
                    mapping: mapping.to_vec(),
                }),
            ) {
                Ok(dec) => Some(dec),
                Err(rc) => return IpcResponse::err(rc),
            },
            None => None,
        };
        if let Ok(mut guard) = self.state.lock() {
            guard.decoders_opened = guard.decoders_opened.saturating_add(1);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(
                HardwareOpusDecoder::with_backend(
                    sample_rate,
                    channel_count,
                    packets_decoded,
                    real_frames_decoded,
                    silence_frames_emitted,
                    decode_errors,
                    peak_abs_sample,
                    decoder,
                )
                .holding(slot),
            ))],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for HardwareOpusDecoderManager {
    crate::ipc::saved_service!(HardwareOpusDecoderManager);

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

/// The streams of a multi-stream decoder.
#[derive(Debug, Clone, viberden_state::SaveState)]
struct OpusStreams {
    total: u32,
    stereo: u32,
    mapping: Vec<u8>,
}

/// A decoder of the program. A save state has how it was opened, not what it remembers of the
/// packets before: the first packet after loading is decoded without them.
#[derive(Debug)]
struct OpenDecoder {
    sample_rate: u32,
    channel_count: u32,
    streams: Option<OpusStreams>,
    instance: Box<dyn HwOpusDecoderInstance>,
}

impl OpenDecoder {
    fn open(
        backend: &dyn HwOpusBackend,
        sample_rate: u32,
        channel_count: u32,
        streams: Option<OpusStreams>,
    ) -> Result<Self, ResultCode> {
        let instance = match &streams {
            None => backend.open_single(sample_rate, channel_count),
            Some(of) => {
                backend.open_multi(sample_rate, channel_count, of.total, of.stereo, &of.mapping)
            }
        }?;
        Ok(Self {
            sample_rate,
            channel_count,
            streams,
            instance,
        })
    }
}

impl SaveState for OpenDecoder {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.sample_rate.save(w)?;
        self.channel_count.save(w)?;
        self.streams.save(w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let missing = StateError::MissingHost("the Opus decoder");
        let backend = r.host::<Option<Arc<dyn HwOpusBackend>>>()?.ok_or(missing)?;
        let (sample_rate, channel_count) = (SaveState::load(r)?, SaveState::load(r)?);
        Self::open(&*backend, sample_rate, channel_count, SaveState::load(r)?)
            .map_err(|_| StateError::Value("Opus decoder"))
    }
}

/// Horizon OS `nn::codec::detail::IHardwareOpusDecoder` decoder session.
#[derive(Debug, viberden_state::SaveState)]
pub struct HardwareOpusDecoder {
    sample_rate: u32,
    channel_count: u32,
    packets_decoded: Arc<AtomicU64>,
    real_frames_decoded: Arc<AtomicU64>,
    silence_frames_emitted: Arc<AtomicU64>,
    decode_errors: Arc<AtomicU64>,
    peak_abs_sample: Arc<AtomicU32>,
    decoder: Option<OpenDecoder>,
    #[state(skip, reason = "holds nothing between two packets")]
    pcm_scratch: Vec<i16>,
    /// Keeps one of the console's decoders taken while the session is open.
    slot: Option<Arc<()>>,
}

impl HardwareOpusDecoder {
    /// Creates a silence-fallback `IHardwareOpusDecoder`.
    #[must_use]
    pub fn new(
        sample_rate: u32,
        channel_count: u32,
        packets_decoded: Arc<AtomicU64>,
        silence_frames_emitted: Arc<AtomicU64>,
    ) -> Self {
        Self::with_backend(
            sample_rate,
            channel_count,
            packets_decoded,
            Arc::new(AtomicU64::new(0)),
            silence_frames_emitted,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU32::new(0)),
            None,
        )
    }

    /// Creates an `IHardwareOpusDecoder` optionally backed by a real Opus decoder instance.
    #[expect(
        clippy::too_many_arguments,
        reason = "injects shared diagnostic atomics alongside sample parameters and optional decoder"
    )]
    #[must_use]
    fn with_backend(
        sample_rate: u32,
        channel_count: u32,
        packets_decoded: Arc<AtomicU64>,
        real_frames_decoded: Arc<AtomicU64>,
        silence_frames_emitted: Arc<AtomicU64>,
        decode_errors: Arc<AtomicU64>,
        peak_abs_sample: Arc<AtomicU32>,
        decoder: Option<OpenDecoder>,
    ) -> Self {
        Self {
            sample_rate,
            channel_count,
            packets_decoded,
            real_frames_decoded,
            silence_frames_emitted,
            decode_errors,
            peak_abs_sample,
            decoder,
            pcm_scratch: Vec::new(),
            slot: None,
        }
    }

    fn holding(mut self, slot: Arc<()>) -> Self {
        self.slot = Some(slot);
        self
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

    fn decode(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        with_perf: bool,
        allow_reset: bool,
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

        let expected_samples = match self.parse_packet_sample_count(packet) {
            Ok(samples) => samples,
            Err(rc) => return IpcResponse::err(rc),
        };
        let out_cap = req.buffer_b_lens.first().copied().unwrap_or(0);
        let chs_usize = usize::try_from(self.channel_count).unwrap_or(0);
        let bytes_per_sample_frame = chs_usize.saturating_mul(2);
        let Some(expected_pcm_bytes) =
            (expected_samples as usize).checked_mul(bytes_per_sample_frame)
        else {
            return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
        };
        if expected_pcm_bytes > crate::ipc::MAX_BUFFER_COPY_BYTES_PER_DESC {
            return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
        }
        if out_cap < expected_pcm_bytes {
            return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
        }
        let read_u32 = u32::try_from(total_read).unwrap_or(u32::MAX);

        let (decoded_samples, pcm_out_bytes) = if let Some(decoder) = self.decoder.as_mut() {
            let cap_frames = out_cap
                .checked_div(bytes_per_sample_frame)
                .unwrap_or(0)
                .min(OPUS_MAX_PACKET_FRAMES_48KHZ);
            let scratch_samples = cap_frames.saturating_mul(chs_usize);
            if self.pcm_scratch.len() < scratch_samples {
                self.pcm_scratch.resize(scratch_samples, 0);
            }
            let Some(pcm_slice) = self.pcm_scratch.get_mut(..scratch_samples) else {
                return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
            };
            let reset = allow_reset && req.raw_in.first().copied().unwrap_or(0) != 0;
            let frames = match decoder.instance.decode_i16(packet, reset, pcm_slice) {
                Ok(n) => n,
                Err(rc) => {
                    self.decode_errors.fetch_add(1, Ordering::Relaxed);
                    return IpcResponse::err(rc);
                }
            };
            let total_i16 = usize::try_from(frames)
                .unwrap_or(0)
                .saturating_mul(chs_usize);
            let Some(used_pcm) = pcm_slice.get(..total_i16) else {
                self.decode_errors.fetch_add(1, Ordering::Relaxed);
                return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
            };
            let out_byte_len = total_i16.saturating_mul(2);
            if out_byte_len > out_cap || out_byte_len > crate::ipc::MAX_BUFFER_COPY_BYTES_PER_DESC {
                self.decode_errors.fetch_add(1, Ordering::Relaxed);
                return IpcResponse::err(HWOPUS_BUFFER_TOO_SMALL);
            }
            let mut bytes = Vec::with_capacity(out_byte_len);
            let mut pkt_peak = 0_u32;
            for &sample in used_pcm {
                pkt_peak = pkt_peak.max(u32::from(sample.unsigned_abs()));
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            // Relaxed ordering: diagnostic counters only, never used for cross-thread synchronization.
            self.packets_decoded.fetch_add(1, Ordering::Relaxed);
            self.real_frames_decoded
                .fetch_add(u64::from(frames), Ordering::Relaxed);
            if pkt_peak > 0 {
                self.peak_abs_sample.fetch_max(pkt_peak, Ordering::Relaxed);
            }
            (frames, bytes)
        } else {
            // Relaxed ordering: diagnostic counters only, never used for cross-thread synchronization.
            self.packets_decoded.fetch_add(1, Ordering::Relaxed);
            self.silence_frames_emitted
                .fetch_add(u64::from(expected_samples), Ordering::Relaxed);
            ctx.record_stub_ok(self.interface_name(), req.cmd_id);
            (expected_samples, vec![0_u8; expected_pcm_bytes])
        };

        let mut raw_out = Vec::with_capacity(if with_perf { 16 } else { 8 });
        raw_out.extend_from_slice(&read_u32.to_le_bytes());
        raw_out.extend_from_slice(&decoded_samples.to_le_bytes());
        if with_perf {
            raw_out.extend_from_slice(&0_u64.to_le_bytes());
        }

        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: if req.buffer_b_lens.is_empty() {
                Vec::new()
            } else {
                vec![(0, pcm_out_bytes)]
            },
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for HardwareOpusDecoder {
    crate::ipc::saved_service!(HardwareOpusDecoder);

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
            0 | 2 => self.decode(ctx, req, false, false),
            1 | 3 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok()
            }
            4 | 5 => self.decode(ctx, req, true, false),
            6..=9 => self.decode(ctx, req, true, true),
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
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorX};
    use crate::ipc::{IpcBridge, IpcRouter};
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
    fn the_console_has_24_decoders_and_a_closed_one_can_be_opened_again() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hwopus", || Box::new(HardwareOpusDecoderManager::new()))
            .unwrap();
        let (_gh, mgr) = open_direct_session(&mut kernel, &mut router, "hwopus");
        let mut mem = MockGuestMem::new();
        let params = [48_000_u32.to_le_bytes(), 2_u32.to_le_bytes()].concat();
        let request = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &params);
        let mut open = Vec::new();
        for _ in 0..24 {
            let resp = send_cmif(&mut router, &mut kernel, caller, mgr, &mut mem, &request);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            open.push(resp.move_handles[0]);
        }
        let refused = send_cmif(&mut router, &mut kernel, caller, mgr, &mut mem, &request);
        assert_eq!(refused.result, HWOPUS_OUT_OF_DECODERS);
        assert_eq!(refused.result.raw(), 0x3026F);
        let closed = resolve_move_session(&kernel, open[0]);
        router.reclaim_session(&mut kernel, closed);
        let again = send_cmif(&mut router, &mut kernel, caller, mgr, &mut mem, &request);
        assert_eq!(again.result, ResultCode::SUCCESS);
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

    #[test]
    fn hwopus_real_backend_decodes_pcm_forwards_reset_and_multistream_mapping() {
        #[derive(Debug)]
        struct MockOpusInst {
            channels: u32,
            last_reset: Arc<Mutex<Vec<bool>>>,
        }
        impl HwOpusDecoderInstance for MockOpusInst {
            fn decode_i16(
                &mut self,
                _packet: &[u8],
                reset: bool,
                out_pcm: &mut [i16],
            ) -> Result<u32, ResultCode> {
                self.last_reset.lock().unwrap().push(reset);
                let frames = 240_usize;
                let total = frames * usize::try_from(self.channels).unwrap();
                for (i, slot) in out_pcm.iter_mut().take(total).enumerate() {
                    *slot = i16::try_from((i % 100) + 1000).unwrap();
                }
                Ok(u32::try_from(frames).unwrap())
            }
        }
        #[derive(Debug, Default)]
        struct MockOpusBackend {
            resets: Arc<Mutex<Vec<bool>>>,
            seen_mappings: Arc<Mutex<Vec<Vec<u8>>>>,
        }
        impl HwOpusBackend for MockOpusBackend {
            fn open_single(
                &self,
                _sr: u32,
                ch: u32,
            ) -> Result<Box<dyn HwOpusDecoderInstance>, ResultCode> {
                Ok(Box::new(MockOpusInst {
                    channels: ch,
                    last_reset: Arc::clone(&self.resets),
                }))
            }
            fn open_multi(
                &self,
                _sr: u32,
                ch: u32,
                _tot: u32,
                _st: u32,
                mapping: &[u8],
            ) -> Result<Box<dyn HwOpusDecoderInstance>, ResultCode> {
                self.seen_mappings.lock().unwrap().push(mapping.to_vec());
                Ok(Box::new(MockOpusInst {
                    channels: ch,
                    last_reset: Arc::clone(&self.resets),
                }))
            }
        }

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let backend = Arc::new(MockOpusBackend::default());
        let state = Arc::new(Mutex::new(HwOpusState::new()));
        state
            .lock()
            .unwrap()
            .set_backend(Arc::clone(&backend) as Arc<dyn HwOpusBackend>);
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

        // Single-stream decode with reset=true (cmd=8).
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

        let mut pkt = Vec::new();
        pkt.extend_from_slice(&2_u32.to_be_bytes());
        pkt.extend_from_slice(&0_u32.to_be_bytes());
        pkt.extend_from_slice(&[0x88, 0x00]); // CELT 5ms = 240 samples
        mem.write_raw(BUF_A0_VA, &pkt);
        let a0 = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(pkt.len()).unwrap(),
            flags: 0,
        }];
        let b0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 4096,
            flags: 0,
        }];
        let resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dec_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &a0, &b0, &[], 8, &[1]),
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let decoded_samples =
            u32::from_le_bytes(resp.raw_out.get(4..8).unwrap().try_into().unwrap());
        assert_eq!(decoded_samples, 240);
        let pcm_bytes = mem.read_raw(BUF_B0_VA, 4);
        assert_eq!(i16::from_le_bytes([pcm_bytes[0], pcm_bytes[1]]), 1000);
        assert_eq!(i16::from_le_bytes([pcm_bytes[2], pcm_bytes[3]]), 1001);
        assert_eq!(*backend.resets.lock().unwrap(), vec![true]);

        let diag = state.lock().unwrap().diagnostics();
        assert_eq!(diag.real_frames_decoded, 240);
        assert_eq!(diag.silence_frames_emitted, 0);
        assert_eq!(diag.peak_abs_sample, 1099);

        // Multi-stream Ex open verifies mappings slice at offset 0x18.
        let mut ms_ex = vec![0_u8; OPUS_MULTI_STREAM_PARAMETERS_EX_SIZE];
        ms_ex[0..4].copy_from_slice(&48_000_u32.to_le_bytes());
        ms_ex[4..8].copy_from_slice(&6_u32.to_le_bytes());
        ms_ex[8..12].copy_from_slice(&4_u32.to_le_bytes());
        ms_ex[12..16].copy_from_slice(&2_u32.to_le_bytes());
        ms_ex[0x18..0x1E].copy_from_slice(&[0, 4, 1, 2, 3, 5]);
        mem.write_raw(BUF_X0_VA, &ms_ex);
        let x0 = [BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(OPUS_MULTI_STREAM_PARAMETERS_EX_SIZE).unwrap(),
        }];
        let open_ms = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &x0, &[], &[], &[], 6, &[]),
        );
        assert_eq!(open_ms.result, ResultCode::SUCCESS);
        assert_eq!(
            *backend.seen_mappings.lock().unwrap(),
            vec![vec![0, 4, 1, 2, 3, 5]]
        );
    }
}
