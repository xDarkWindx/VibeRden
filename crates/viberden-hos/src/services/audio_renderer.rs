//! Horizon OS pure Layer 1 `audren:u` DSP audio renderer (`#![forbid(unsafe_code)]`).
//!
//! Direct Rust port of `Vibeden/src/audio_core/renderer/` refactored into bounds-checked,
//! allocation-free steady-state structs (zero raw pointers, zero `unsafe`, zero guest-triggered
//! panics).
//!
//! Executes in IPC Step 3 (outside `KernelLock`) with full `&mut dyn GuestMemoryAccess` so
//! voice wavebuffers, ADPCM coefficients/contexts, `Aux`/`Capture` ring buffers, and
//! `CircularBufferSink` writes never acquire `SessionCoherenceGate` under `KernelLock`.

use std::sync::Arc;

use viberden_memory_model::GuestMemoryAccess;
use viberden_types::{GuestVAddr, WriterId};

use super::audio::{
    AUDIO_UPDATE_DATA_HEADER_SIZE, AudioPcmSink, AudioRendererParams, decode_audio_revision,
};

const MAX_CHANNELS: usize = 6;
const MAX_MIX_BUFFERS: usize = 24;
const MAX_WAVE_BUFFERS: usize = 4;
const MAX_BIQUAD_FILTERS: usize = 2;
const MAX_MIX_TOTAL_BUFFERS: usize = 256;
const MAX_SAMPLE_COUNT: usize = 1024;
const MAX_VOICES: usize = 1024;
const MAX_EFFECTS: usize = 256;
const MAX_SINKS: usize = 32;
const MAX_SUB_MIXES: usize = 256;
const MAX_SPLITTERS: usize = 1024;
const MAX_SPLITTER_DESTS: usize = 2048;

const UNUSED_MIX_ID: i32 = i32::MAX;
const UNUSED_SPLITTER_ID: i32 = -1;
const FINAL_MIX_ID: i32 = 0;

const POOL_STATE_REQUEST_DETACH: u32 = 2;
const POOL_STATE_DETACHED: u32 = 3;
const POOL_STATE_REQUEST_ATTACH: u32 = 4;
const POOL_STATE_ATTACHED: u32 = 5;

const MEMORY_POOL_IN_SIZE: usize = 0x20;
const MEMORY_POOL_OUT_SIZE: usize = 0x10;
const VOICE_RESOURCE_IN_SIZE: usize = 0x70;
const VOICE_IN_V1_SIZE: usize = 0x170;
const VOICE_IN_V2_SIZE: usize = 0x188;
const VOICE_OUT_SIZE: usize = 0x10;
const WAVE_BUFFER_INTERNAL_SIZE: usize = 0x38;
const EFFECT_IN_SIZE: usize = 0xC0;
const EFFECT_OUT_V1_SIZE: usize = 0x10;
const EFFECT_OUT_V2_SIZE: usize = 0x90;
const MIX_IN_SIZE: usize = 0x930;
const MIX_DIRTY_HEADER_SIZE: usize = 0x20;
const SINK_IN_SIZE: usize = 0x140;
const SINK_OUT_SIZE: usize = 0x20;
const PERF_OUT_SIZE: usize = 0x10;
const BEHAVIOR_OUT_SIZE: usize = 0xB0;
const RENDER_INFO_OUT_SIZE: usize = 0x10;

const SPLITTER_HEADER_MAGIC: u32 = u32::from_le_bytes(*b"SNDH");
const SPLITTER_INFO_MAGIC: u32 = u32::from_le_bytes(*b"SNDI");
const SPLITTER_DEST_MAGIC: u32 = u32::from_le_bytes(*b"SNDD");
const SPLITTER_HEADER_SIZE: usize = 0x20;
const SPLITTER_DEST_V1_SIZE: usize = 0x70;
const SPLITTER_DEST_V2A_SIZE: usize = 0x90;
const SPLITTER_DEST_V2B_SIZE: usize = 0xA8;

const FRAC_BITS: u32 = 15;
const FRAC_ONE: i64 = 1_i64 << FRAC_BITS;
const FRAC_MASK: i64 = FRAC_ONE - 1;
const RESAMPLE_HISTORY_TAPS: usize = 4;
const TEMP_PCM_CAP: usize = 0x4000;

const EFFECT_OUT_USED: u8 = 3;
const EFFECT_OUT_REMOVED: u8 = 4;

const AUX_INFO_DSP_SIZE: u64 = 0x40;
const AUX_BUFFER_INFO_SIZE: u64 = 0x80;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
enum ServerPlayState {
    Started,
    #[default]
    Stopped,
    RequestStop,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
enum SampleFormat {
    #[default]
    Invalid,
    PcmInt8,
    PcmInt16,
    PcmFloat,
    Adpcm,
}

impl SampleFormat {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PcmInt8,
            2 => Self::PcmInt16,
            5 => Self::PcmFloat,
            6 => Self::Adpcm,
            _ => Self::Invalid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
enum SrcQuality {
    #[default]
    Medium,
    High,
    Low,
}

impl SrcQuality {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::High,
            2 => Self::Low,
            _ => Self::Medium,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, viberden_state::SaveState)]
struct BiquadParam {
    enabled: bool,
    b: [f64; 3],
    a: [f64; 2],
}

#[derive(Debug, Clone, Copy, Default, viberden_state::SaveState)]
struct BiquadState {
    s0: f64,
    s1: f64,
    s2: f64,
    s3: f64,
}

#[derive(Debug, Clone, Copy, Default, viberden_state::SaveState)]
struct AdpcmContext {
    header: u16,
    yn0: i16,
    yn1: i16,
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct WaveBuffer {
    address: u64,
    size: u64,
    start_offset: u32,
    end_offset: u32,
    loop_enabled: bool,
    stream_ended: bool,
    sent_to_dsp: bool,
    loop_count: i32,
    context_address: u64,
    context_size: u64,
    loop_start_offset: u32,
    loop_end_offset: u32,
}

impl Default for WaveBuffer {
    fn default() -> Self {
        Self {
            address: 0,
            size: 0,
            start_offset: 0,
            end_offset: 0,
            loop_enabled: false,
            stream_ended: false,
            sent_to_dsp: true,
            loop_count: 0,
            context_address: 0,
            context_size: 0,
            loop_start_offset: 0,
            loop_end_offset: 0,
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct VoiceChannelResource {
    in_use: bool,
    mix_volumes: [f32; MAX_MIX_BUFFERS],
    prev_mix_volumes: [f32; MAX_MIX_BUFFERS],
}

impl Default for VoiceChannelResource {
    fn default() -> Self {
        Self {
            in_use: false,
            mix_volumes: [0.0; MAX_MIX_BUFFERS],
            prev_mix_volumes: [0.0; MAX_MIX_BUFFERS],
        }
    }
}

#[derive(Debug, Clone, Default, viberden_state::SaveState)]
struct VoiceState {
    played_sample_count: u64,
    offset: u32,
    wave_buffer_index: usize,
    wave_buffer_valid: [bool; MAX_WAVE_BUFFERS],
    wave_buffers_consumed: u32,
    sample_history: [i16; RESAMPLE_HISTORY_TAPS],
    fraction_q15: i64,
    adpcm_context: AdpcmContext,
    biquad_states: [BiquadState; MAX_BIQUAD_FILTERS],
    loop_count: i32,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors Horizon OS VoiceInfo state flags directly"
)]
#[derive(viberden_state::SaveState)]
struct VoiceInfo {
    id: u32,
    in_use: bool,
    is_new: bool,
    current_play_state: ServerPlayState,
    last_play_state: ServerPlayState,
    was_playing: bool,
    sample_format: SampleFormat,
    sample_rate: u32,
    priority: i32,
    sort_order: i32,
    channel_count: usize,
    pitch: f32,
    volume: f32,
    prev_volume: f32,
    biquads: [BiquadParam; MAX_BIQUAD_FILTERS],
    biquad_initialized: [bool; MAX_BIQUAD_FILTERS],
    wave_buffer_count: u32,
    wave_buffer_index: usize,
    src_data_address: u64,
    src_data_size: u64,
    mix_id: i32,
    splitter_id: i32,
    wavebuffers: [WaveBuffer; MAX_WAVE_BUFFERS],
    channel_resource_ids: [usize; MAX_CHANNELS],
    flush_buffer_count: u32,
    reset_played_at_loop: bool,
    skip_pitch_and_src: bool,
    src_quality: SrcQuality,
    voice_dropped: bool,
}

impl Default for VoiceInfo {
    fn default() -> Self {
        Self {
            id: 0,
            in_use: false,
            is_new: false,
            current_play_state: ServerPlayState::Stopped,
            last_play_state: ServerPlayState::Stopped,
            was_playing: false,
            sample_format: SampleFormat::Invalid,
            sample_rate: 0,
            priority: 0xFF,
            sort_order: 0,
            channel_count: 0,
            pitch: 1.0,
            volume: 0.0,
            prev_volume: 0.0,
            biquads: [BiquadParam::default(); MAX_BIQUAD_FILTERS],
            biquad_initialized: [false; MAX_BIQUAD_FILTERS],
            wave_buffer_count: 0,
            wave_buffer_index: 0,
            src_data_address: 0,
            src_data_size: 0,
            mix_id: UNUSED_MIX_ID,
            splitter_id: UNUSED_SPLITTER_ID,
            wavebuffers: [WaveBuffer::default(); MAX_WAVE_BUFFERS],
            channel_resource_ids: [0; MAX_CHANNELS],
            flush_buffer_count: 0,
            reset_played_at_loop: false,
            skip_pitch_and_src: false,
            src_quality: SrcQuality::Medium,
            voice_dropped: false,
        }
    }
}

impl VoiceInfo {
    fn reset(&mut self) {
        *self = Self::default();
    }

    const fn has_any_connection(&self) -> bool {
        self.mix_id != UNUSED_MIX_ID || self.splitter_id != UNUSED_SPLITTER_ID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
enum EffectKind {
    #[default]
    Invalid,
    BufferMixer,
    Aux,
    Delay,
    Reverb,
    I3dl2Reverb,
    BiquadFilter,
    LightLimiter,
    Capture,
    Compressor,
}

impl EffectKind {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::BufferMixer,
            2 => Self::Aux,
            3 => Self::Delay,
            4 => Self::Reverb,
            5 => Self::I3dl2Reverb,
            6 => Self::BiquadFilter,
            7 => Self::LightLimiter,
            8 => Self::Capture,
            9 => Self::Compressor,
            _ => Self::Invalid,
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct EffectInfo {
    kind: EffectKind,
    enabled: bool,
    was_new: bool,
    usage_enabled: bool,
    mix_id: i32,
    process_order: i32,
    specific: [u8; 0xA0],
    biquad_states: [BiquadState; MAX_CHANNELS],
}

impl Default for EffectInfo {
    fn default() -> Self {
        Self {
            kind: EffectKind::Invalid,
            enabled: false,
            was_new: false,
            usage_enabled: false,
            mix_id: UNUSED_MIX_ID,
            process_order: -1,
            specific: [0; 0xA0],
            biquad_states: [BiquadState::default(); MAX_CHANNELS],
        }
    }
}

#[derive(Debug, Clone, Default, viberden_state::SaveState)]
struct SplitterInfoState {
    sample_rate: u32,
    destinations: Vec<usize>,
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct SplitterDestState {
    in_use: bool,
    mix_id: i32,
    mix_volumes: [f32; MAX_MIX_BUFFERS],
    prev_mix_volumes: [f32; MAX_MIX_BUFFERS],
    need_update: bool,
}

impl Default for SplitterDestState {
    fn default() -> Self {
        Self {
            in_use: false,
            mix_id: UNUSED_MIX_ID,
            mix_volumes: [0.0; MAX_MIX_BUFFERS],
            prev_mix_volumes: [0.0; MAX_MIX_BUFFERS],
            need_update: false,
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct MixInfo {
    in_use: bool,
    mix_id: i32,
    volume: f32,
    sample_rate: u32,
    buffer_count: usize,
    buffer_offset: usize,
    dst_mix_id: i32,
    dst_splitter_id: i32,
    mix_volumes: [[f32; MAX_MIX_BUFFERS]; MAX_MIX_BUFFERS],
    effect_order: Vec<usize>,
}

impl Default for MixInfo {
    fn default() -> Self {
        Self {
            in_use: false,
            mix_id: UNUSED_MIX_ID,
            volume: 1.0,
            sample_rate: 48_000,
            buffer_count: 0,
            buffer_offset: 0,
            dst_mix_id: UNUSED_MIX_ID,
            dst_splitter_id: UNUSED_SPLITTER_ID,
            mix_volumes: [[0.0; MAX_MIX_BUFFERS]; MAX_MIX_BUFFERS],
            effect_order: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
enum SinkKind {
    #[default]
    Invalid,
    Device,
    CircularBuffer,
}

impl SinkKind {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Device,
            2 => Self::CircularBuffer,
            _ => Self::Invalid,
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct SinkInfo {
    kind: SinkKind,
    in_use: bool,
    device_name: String,
    input_count: usize,
    inputs: [i8; MAX_CHANNELS],
    downmix_enabled: bool,
    downmix_coeff: [f32; 4],
    circ_address: u64,
    circ_size: u32,
    circ_sample_count: u32,
    circ_current_pos: u32,
    circ_last_pos: u32,
    circ_last_pos2: u32,
}

impl Default for SinkInfo {
    fn default() -> Self {
        Self {
            kind: SinkKind::Invalid,
            in_use: false,
            device_name: String::new(),
            input_count: 0,
            inputs: [0; MAX_CHANNELS],
            downmix_enabled: false,
            downmix_coeff: [1.0, 0.707_106_77, 0.0, 0.707_106_77],
            circ_address: 0,
            circ_size: 0,
            circ_sample_count: 0,
            circ_current_pos: 0,
            circ_last_pos: 0,
            circ_last_pos2: 0,
        }
    }
}

/// Per-stage DSP diagnostic counters for `audren:u` sessions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct AudrenDiagStats {
    /// Last decoded `audren:u` revision number.
    pub last_rev: u32,
    /// Total `RequestUpdate` calls processed.
    pub updates: u64,
    /// Total active audio frames rendered.
    pub active_frames: u64,
    /// Total voice-frames observed in `Started` state.
    pub voices_started: u64,
    /// Total voice-frames that entered decoding with a valid wavebuffer.
    pub voices_ran: u64,
    /// Total source samples decoded across all voices.
    pub decoded_samples: u64,
    /// Bitmask of voice sample formats seen (`1=i8, 2=i16, 4=f32, 8=adpcm`).
    pub fmt_mask: u32,
    /// Peak absolute sample right after decode/resample.
    pub peak_decoded: u32,
    /// Peak absolute sample after per-voice biquad + volume ramp.
    pub peak_post_vol: u32,
    /// Peak absolute sample in mix buffers after voice routing.
    pub peak_after_voices: u32,
    /// Peak absolute sample in `FinalMix` right before sinks.
    pub peak_final_mix: u32,
    /// Total active `Aux` effect executions.
    pub aux_calls: u64,
    /// Peak absolute sample returned from guest `Aux` return buffers.
    pub aux_ret_peak: u32,
    /// Total voice-channel mixes routed directly via `mix_id`.
    pub direct_routes: u64,
    /// Total voice-channel mixes routed via `splitter_id`.
    pub splitter_routes: u64,
    /// Total `DeviceSink` frames submitted.
    pub device_sink_calls: u64,
}

impl AudrenDiagStats {
    /// Merges counters from `other` into `self`.
    pub fn merge(&mut self, other: Self) {
        if other.last_rev != 0 {
            self.last_rev = other.last_rev;
        }
        self.updates = self.updates.saturating_add(other.updates);
        self.active_frames = self.active_frames.saturating_add(other.active_frames);
        self.voices_started = self.voices_started.saturating_add(other.voices_started);
        self.voices_ran = self.voices_ran.saturating_add(other.voices_ran);
        self.decoded_samples = self.decoded_samples.saturating_add(other.decoded_samples);
        self.fmt_mask |= other.fmt_mask;
        self.peak_decoded = self.peak_decoded.max(other.peak_decoded);
        self.peak_post_vol = self.peak_post_vol.max(other.peak_post_vol);
        self.peak_after_voices = self.peak_after_voices.max(other.peak_after_voices);
        self.peak_final_mix = self.peak_final_mix.max(other.peak_final_mix);
        self.aux_calls = self.aux_calls.saturating_add(other.aux_calls);
        self.aux_ret_peak = self.aux_ret_peak.max(other.aux_ret_peak);
        self.direct_routes = self.direct_routes.saturating_add(other.direct_routes);
        self.splitter_routes = self.splitter_routes.saturating_add(other.splitter_routes);
        self.device_sink_calls = self
            .device_sink_calls
            .saturating_add(other.device_sink_calls);
    }
}

/// Pure Layer 1 `audren:u::IAudioRenderer` stateful DSP engine.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioRendererCore {
    stream_id: u32,
    sample_rate: u32,
    sample_count: usize,
    mix_buffer_count: usize,
    frames_elapsed: u64,
    diag: AudrenDiagStats,
    memory_pool_states: Vec<u32>,
    voice_resources: Vec<VoiceChannelResource>,
    voices: Vec<VoiceInfo>,
    voice_states: Vec<VoiceState>,
    effects: Vec<EffectInfo>,
    splitters: Vec<SplitterInfoState>,
    splitter_dests: Vec<SplitterDestState>,
    mixes: Vec<MixInfo>,
    sorted_mix_indices: Vec<usize>,
    sinks: Vec<SinkInfo>,
    // Pre-allocated steady-state scratch buffers (zero heap allocation per 5 ms audio frame).
    mix_buffers: Vec<i32>,
    temp_pcm: Vec<i16>,
    scratch_bytes: Vec<u8>,
    interleaved_out: Vec<i16>,
}

impl AudioRendererCore {
    /// Initializes a new DSP core from `AudioRendererParams` and an allocated host `stream_id`.
    #[must_use]
    pub fn new(params: AudioRendererParams, stream_id: u32) -> Self {
        let sample_rate = if params.sample_rate == 0 {
            48_000
        } else {
            params.sample_rate
        };
        let sample_count = usize::try_from(params.sample_count)
            .unwrap_or(240)
            .clamp(1, MAX_SAMPLE_COUNT);
        let mix_buffer_count = usize::try_from(params.mixes)
            .unwrap_or(24)
            .clamp(1, MAX_MIX_TOTAL_BUFFERS);
        let voice_count = usize::try_from(params.voices).unwrap_or(0).min(MAX_VOICES);
        let effect_count = usize::try_from(params.effects)
            .unwrap_or(0)
            .min(MAX_EFFECTS);
        let sink_count = usize::try_from(params.sinks).unwrap_or(0).min(MAX_SINKS);
        let sub_mix_count = usize::try_from(params.sub_mixes)
            .unwrap_or(0)
            .min(MAX_SUB_MIXES);
        let mix_total = sub_mix_count.saturating_add(1);
        let splitter_count = usize::try_from(params.splitter_infos)
            .unwrap_or(0)
            .min(MAX_SPLITTERS);
        let splitter_dest_count = usize::try_from(params.splitter_destinations.max(0))
            .unwrap_or(0)
            .min(MAX_SPLITTER_DESTS);

        let mut mixes = vec![MixInfo::default(); mix_total];
        if let Some(final_mix) = mixes.first_mut() {
            final_mix.mix_id = FINAL_MIX_ID;
            final_mix.in_use = true;
            final_mix.buffer_count = mix_buffer_count.min(MAX_MIX_BUFFERS);
            final_mix.sample_rate = sample_rate;
        }
        let sorted_mix_indices: Vec<usize> = (0..mix_total).collect();
        let total_slots = mix_buffer_count.saturating_add(MAX_CHANNELS);

        Self {
            stream_id,
            sample_rate,
            sample_count,
            mix_buffer_count,
            frames_elapsed: 0,
            diag: AudrenDiagStats::default(),
            memory_pool_states: Vec::new(),
            voice_resources: vec![VoiceChannelResource::default(); voice_count],
            voices: vec![VoiceInfo::default(); voice_count],
            voice_states: vec![VoiceState::default(); voice_count],
            effects: vec![EffectInfo::default(); effect_count],
            splitters: vec![SplitterInfoState::default(); splitter_count],
            splitter_dests: vec![SplitterDestState::default(); splitter_dest_count],
            mixes,
            sorted_mix_indices,
            sinks: vec![SinkInfo::default(); sink_count],
            mix_buffers: vec![0_i32; total_slots.saturating_mul(sample_count)],
            temp_pcm: vec![0_i16; TEMP_PCM_CAP],
            scratch_bytes: Vec::with_capacity(4096),
            interleaved_out: Vec::with_capacity(sample_count.saturating_mul(MAX_CHANNELS)),
        }
    }

    /// Returns the host mixer stream identifier owned by this renderer.
    #[must_use]
    pub const fn stream_id(&self) -> u32 {
        self.stream_id
    }

    /// Returns a snapshot of per-stage DSP diagnostic counters.
    #[must_use]
    pub const fn diagnostics(&self) -> AudrenDiagStats {
        self.diag
    }

    /// Parses one `RequestUpdate` input buffer, writes the complete `OutStatus` reply buffer,
    /// and — when `active` is `true` — renders one audio frame and submits PCM to `sink`.
    #[expect(
        clippy::too_many_arguments,
        reason = "audren RequestUpdate sequentially consumes ordered UpdateDataHeader sections"
    )]
    pub fn update_and_render(
        &mut self,
        in_buf: &[u8],
        out_cap: usize,
        active: bool,
        device_volumes: [f32; 3],
        master_volume: f32,
        hle_mem: &mut dyn GuestMemoryAccess,
        sink: &Arc<dyn AudioPcmSink>,
    ) -> Vec<u8> {
        self.update_and_render_frames(
            in_buf,
            out_cap,
            active,
            u32::from(active),
            device_volumes,
            master_volume,
            hle_mem,
            sink,
        )
    }

    /// Parses one `RequestUpdate` input buffer, writes the complete `OutStatus` reply buffer,
    /// and renders `frames_to_render` paced DSP audio frames (0 when called early between 5 ms ticks).
    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "audren RequestUpdate sequentially consumes ordered UpdateDataHeader sections"
    )]
    pub fn update_and_render_frames(
        &mut self,
        in_buf: &[u8],
        out_cap: usize,
        active: bool,
        frames_to_render: u32,
        device_volumes: [f32; 3],
        master_volume: f32,
        hle_mem: &mut dyn GuestMemoryAccess,
        sink: &Arc<dyn AudioPcmSink>,
    ) -> Vec<u8> {
        let mut out = vec![0u8; out_cap];
        if in_buf.len() < AUDIO_UPDATE_DATA_HEADER_SIZE || out_cap < AUDIO_UPDATE_DATA_HEADER_SIZE {
            return out;
        }
        let in_rev = read_u32_le(in_buf, 0x00).unwrap_or(0);
        let Some(rev) = decode_audio_revision(in_rev) else {
            return out;
        };
        self.diag.last_rev = rev;
        self.diag.updates = self.diag.updates.saturating_add(1);

        let in_behaviour_size =
            usize::try_from(read_u32_le(in_buf, 0x04).unwrap_or(0)).unwrap_or(0);
        let in_pool_size = usize::try_from(read_u32_le(in_buf, 0x08).unwrap_or(0)).unwrap_or(0);
        let in_voices_size = usize::try_from(read_u32_le(in_buf, 0x0C).unwrap_or(0)).unwrap_or(0);
        let in_voice_res_size =
            usize::try_from(read_u32_le(in_buf, 0x10).unwrap_or(0)).unwrap_or(0);
        let in_effects_size = usize::try_from(read_u32_le(in_buf, 0x14).unwrap_or(0)).unwrap_or(0);
        let in_mix_size = usize::try_from(read_u32_le(in_buf, 0x18).unwrap_or(0)).unwrap_or(0);
        let in_sinks_size = usize::try_from(read_u32_le(in_buf, 0x1C).unwrap_or(0)).unwrap_or(0);
        let in_perf_size = usize::try_from(read_u32_le(in_buf, 0x20).unwrap_or(0)).unwrap_or(0);
        let in_splitter_size = usize::try_from(read_u32_le(in_buf, 0x24).unwrap_or(0)).unwrap_or(0);

        let pool_count = in_pool_size / MEMORY_POOL_IN_SIZE;
        let out_pool_size = pool_count.saturating_mul(MEMORY_POOL_OUT_SIZE);
        let out_voices_size = if in_voices_size > 0 {
            self.voices.len().saturating_mul(VOICE_OUT_SIZE)
        } else {
            0
        };
        let effect_out_stride = if rev >= 9 {
            EFFECT_OUT_V2_SIZE
        } else {
            EFFECT_OUT_V1_SIZE
        };
        let out_effects_size = if in_effects_size > 0 {
            self.effects.len().saturating_mul(effect_out_stride)
        } else {
            0
        };
        let out_sinks_size = if in_sinks_size > 0 {
            self.sinks.len().saturating_mul(SINK_OUT_SIZE)
        } else {
            0
        };
        let out_perf_size = if in_perf_size > 0 { PERF_OUT_SIZE } else { 0 };
        let out_behaviour_size = if in_behaviour_size > 0 {
            BEHAVIOR_OUT_SIZE
        } else {
            0
        };
        let out_render_info_size = if in_behaviour_size > 0 && rev >= 5 {
            RENDER_INFO_OUT_SIZE
        } else {
            0
        };

        let total_out_size = AUDIO_UPDATE_DATA_HEADER_SIZE
            .saturating_add(out_pool_size)
            .saturating_add(out_voices_size)
            .saturating_add(out_effects_size)
            .saturating_add(out_sinks_size)
            .saturating_add(out_perf_size)
            .saturating_add(out_behaviour_size)
            .saturating_add(out_render_info_size);

        // Output header (0x40 bytes).
        write_u32_le(&mut out, 0x00, in_rev);
        write_u32_le(
            &mut out,
            0x04,
            u32::try_from(out_behaviour_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x08,
            u32::try_from(out_pool_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x0C,
            u32::try_from(out_voices_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x14,
            u32::try_from(out_effects_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x1C,
            u32::try_from(out_sinks_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x20,
            u32::try_from(out_perf_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x28,
            u32::try_from(out_render_info_size).unwrap_or(u32::MAX),
        );
        write_u32_le(
            &mut out,
            0x3C,
            u32::try_from(total_out_size.min(out_cap)).unwrap_or(u32::MAX),
        );

        let mut in_cursor = AUDIO_UPDATE_DATA_HEADER_SIZE;
        let mut out_cursor = AUDIO_UPDATE_DATA_HEADER_SIZE;

        // 1. BehaviorInfo::InParameter
        in_cursor = in_cursor
            .saturating_add(in_behaviour_size)
            .min(in_buf.len());

        // 2. MemoryPools
        if in_pool_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_pool_size);
            self.update_memory_pools(section, pool_count, &mut out, out_cursor);
            in_cursor = in_cursor.saturating_add(in_pool_size).min(in_buf.len());
            out_cursor = out_cursor.saturating_add(out_pool_size).min(out_cap);
        }

        // 3. VoiceChannelResources
        if in_voice_res_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_voice_res_size);
            self.update_voice_channel_resources(section);
            in_cursor = in_cursor
                .saturating_add(in_voice_res_size)
                .min(in_buf.len());
        }

        // 4. Voices
        if in_voices_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_voices_size);
            self.update_voices(section, rev, &mut out, out_cursor);
            in_cursor = in_cursor.saturating_add(in_voices_size).min(in_buf.len());
            out_cursor = out_cursor.saturating_add(out_voices_size).min(out_cap);
        }

        // 5. Effects
        if in_effects_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_effects_size);
            self.update_effects(section, active, effect_out_stride, &mut out, out_cursor);
            in_cursor = in_cursor.saturating_add(in_effects_size).min(in_buf.len());
            out_cursor = out_cursor.saturating_add(out_effects_size).min(out_cap);
        }

        // 6. Splitter (REV2+)
        if rev >= 2 && in_splitter_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_splitter_size);
            self.update_splitters(section, rev);
            in_cursor = in_cursor.saturating_add(in_splitter_size).min(in_buf.len());
        }

        // 7. Mixes
        if in_mix_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_mix_size);
            self.update_mixes(section, rev);
            in_cursor = in_cursor.saturating_add(in_mix_size).min(in_buf.len());
        }

        // 8. Sinks
        if in_sinks_size > 0 {
            let section = slice_bounded(in_buf, in_cursor, in_sinks_size);
            self.update_sinks(section, &mut out, out_cursor);
            out_cursor = out_cursor.saturating_add(out_sinks_size).min(out_cap);
        }

        // 9. Performance + Behavior OutStatus (already zeroed) + RenderInfo (frames_elapsed)
        out_cursor = out_cursor
            .saturating_add(out_perf_size)
            .saturating_add(out_behaviour_size)
            .min(out_cap);
        if out_render_info_size > 0 {
            write_u64_le(&mut out, out_cursor, self.frames_elapsed);
        }

        // Render due audio frames when active (paced to the 5 ms guest clock).
        if active {
            for _ in 0..frames_to_render {
                self.render_frame(device_volumes, master_volume, hle_mem, sink);
                self.frames_elapsed = self.frames_elapsed.saturating_add(1);
            }
        }
        sink.report_audren_diag(self.stream_id, self.diag);

        out
    }

    fn update_memory_pools(
        &mut self,
        section: &[u8],
        pool_count: usize,
        out: &mut [u8],
        out_base: usize,
    ) {
        if self.memory_pool_states.len() < pool_count {
            self.memory_pool_states.resize(pool_count, 0);
        }
        for i in 0..pool_count {
            let in_off = i.saturating_mul(MEMORY_POOL_IN_SIZE);
            let req_state = read_u32_le(section, in_off.saturating_add(0x10)).unwrap_or(0);
            let new_state = match req_state {
                POOL_STATE_REQUEST_ATTACH => POOL_STATE_ATTACHED,
                POOL_STATE_REQUEST_DETACH => POOL_STATE_DETACHED,
                _ => self.memory_pool_states.get(i).copied().unwrap_or(0),
            };
            if let Some(slot) = self.memory_pool_states.get_mut(i) {
                *slot = new_state;
            }
            let out_off = out_base.saturating_add(i.saturating_mul(MEMORY_POOL_OUT_SIZE));
            write_u32_le(out, out_off, new_state);
        }
    }

    fn update_voice_channel_resources(&mut self, section: &[u8]) {
        for (i, res) in self.voice_resources.iter_mut().enumerate() {
            let base = i.saturating_mul(VOICE_RESOURCE_IN_SIZE);
            let Some(entry) = section.get(base..base.saturating_add(VOICE_RESOURCE_IN_SIZE)) else {
                break;
            };
            let in_use = entry.get(0x64).copied().unwrap_or(0) != 0;
            res.in_use = in_use;
            if in_use {
                for ch in 0..MAX_MIX_BUFFERS {
                    let vol = read_f32_le(entry, 0x04_usize.saturating_add(ch.saturating_mul(4)))
                        .unwrap_or(0.0);
                    if let Some(dst) = res.mix_volumes.get_mut(ch) {
                        *dst = sanitize_finite(vol);
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parses both REV1..14 (0x170) and REV15+ (0x188) VoiceInfo::InParameter layouts"
    )]
    fn update_voices(&mut self, section: &[u8], rev: u32, out: &mut [u8], out_base: usize) {
        for v in &mut self.voices {
            v.in_use = false;
        }
        let use_v2 = rev >= 15;
        let stride = if use_v2 {
            VOICE_IN_V2_SIZE
        } else {
            VOICE_IN_V1_SIZE
        };
        let voice_count = self.voices.len();

        for i in 0..voice_count {
            let base = i.saturating_mul(stride);
            let Some(entry) = section.get(base..base.saturating_add(stride)) else {
                break;
            };
            let in_use = entry.get(0x009).copied().unwrap_or(0) != 0;
            if !in_use {
                continue;
            }
            let id = read_u32_le(entry, 0x000).unwrap_or(0);
            let voice_idx = usize::try_from(id).unwrap_or(usize::MAX);
            if voice_idx >= voice_count {
                continue;
            }
            let is_new = entry.get(0x008).copied().unwrap_or(0) != 0;
            let play_state_raw = entry.get(0x00A).copied().unwrap_or(1);
            let sample_format = SampleFormat::from_u8(entry.get(0x00B).copied().unwrap_or(0));
            let sample_rate = read_u32_le(entry, 0x00C).unwrap_or(0);
            let priority = read_i32_le(entry, 0x010).unwrap_or(0xFF);
            let sort_order = read_i32_le(entry, 0x014).unwrap_or(0);
            let channel_count = usize::try_from(read_u32_le(entry, 0x018).unwrap_or(0))
                .unwrap_or(0)
                .min(MAX_CHANNELS);
            let pitch = sanitize_finite(read_f32_le(entry, 0x01C).unwrap_or(1.0));
            let volume = sanitize_finite(read_f32_le(entry, 0x020).unwrap_or(0.0));

            let mut biquads = [BiquadParam::default(); MAX_BIQUAD_FILTERS];
            let (
                wave_buffer_count,
                wave_buffer_index,
                src_data_address,
                src_data_size,
                mix_id,
                splitter_id,
                wb_base,
                ch_res_base,
                clear_drop_off,
                flush_off,
                flags_off,
                src_qual_off,
            ) = if use_v2 {
                for (fidx, bq) in biquads.iter_mut().enumerate() {
                    let off = 0x024_usize.saturating_add(fidx.saturating_mul(0x18));
                    bq.enabled = entry.get(off).copied().unwrap_or(0) != 0;
                    bq.b = [
                        f64::from(sanitize_finite(
                            read_f32_le(entry, off.saturating_add(0x04)).unwrap_or(0.0),
                        )),
                        f64::from(sanitize_finite(
                            read_f32_le(entry, off.saturating_add(0x08)).unwrap_or(0.0),
                        )),
                        f64::from(sanitize_finite(
                            read_f32_le(entry, off.saturating_add(0x0C)).unwrap_or(0.0),
                        )),
                    ];
                    bq.a = [
                        f64::from(sanitize_finite(
                            read_f32_le(entry, off.saturating_add(0x10)).unwrap_or(0.0),
                        )),
                        f64::from(sanitize_finite(
                            read_f32_le(entry, off.saturating_add(0x14)).unwrap_or(0.0),
                        )),
                    ];
                }
                (
                    read_u32_le(entry, 0x054).unwrap_or(0),
                    usize::try_from(read_u32_le(entry, 0x058).unwrap_or(0)).unwrap_or(0),
                    read_u64_le(entry, 0x060).unwrap_or(0),
                    read_u64_le(entry, 0x068).unwrap_or(0),
                    read_i32_le(entry, 0x070).unwrap_or(UNUSED_MIX_ID),
                    read_i32_le(entry, 0x074).unwrap_or(UNUSED_SPLITTER_ID),
                    0x078_usize,
                    0x158_usize,
                    0x170_usize,
                    0x171_usize,
                    0x174_usize,
                    0x176_usize,
                )
            } else {
                const Q14_INV: f64 = 1.0 / 16_384.0;
                for (fidx, bq) in biquads.iter_mut().enumerate() {
                    let off = 0x024_usize.saturating_add(fidx.saturating_mul(0x0C));
                    bq.enabled = entry.get(off).copied().unwrap_or(0) != 0;
                    bq.b = [
                        f64::from(read_i16_le(entry, off.saturating_add(0x02)).unwrap_or(0))
                            * Q14_INV,
                        f64::from(read_i16_le(entry, off.saturating_add(0x04)).unwrap_or(0))
                            * Q14_INV,
                        f64::from(read_i16_le(entry, off.saturating_add(0x06)).unwrap_or(0))
                            * Q14_INV,
                    ];
                    bq.a = [
                        f64::from(read_i16_le(entry, off.saturating_add(0x08)).unwrap_or(0))
                            * Q14_INV,
                        f64::from(read_i16_le(entry, off.saturating_add(0x0A)).unwrap_or(0))
                            * Q14_INV,
                    ];
                }
                (
                    read_u32_le(entry, 0x03C).unwrap_or(0),
                    usize::from(read_u16_le(entry, 0x040).unwrap_or(0)),
                    read_u64_le(entry, 0x048).unwrap_or(0),
                    read_u64_le(entry, 0x050).unwrap_or(0),
                    read_i32_le(entry, 0x058).unwrap_or(UNUSED_MIX_ID),
                    read_i32_le(entry, 0x05C).unwrap_or(UNUSED_SPLITTER_ID),
                    0x060_usize,
                    0x140_usize,
                    0x158_usize,
                    0x159_usize,
                    0x15C_usize,
                    0x15E_usize,
                )
            };

            let mut ch_res_ids = [0_usize; MAX_CHANNELS];
            for ch in 0..channel_count {
                let raw = read_u32_le(entry, ch_res_base.saturating_add(ch.saturating_mul(4)))
                    .unwrap_or(0);
                let idx = usize::try_from(raw).unwrap_or(0);
                if let Some(slot) = ch_res_ids.get_mut(ch) {
                    *slot = idx;
                }
            }

            if is_new {
                if let Some(v) = self.voices.get_mut(voice_idx) {
                    v.reset();
                }
                for ch in 0..channel_count {
                    let rid = ch_res_ids.get(ch).copied().unwrap_or(0);
                    if let Some(st) = self.voice_states.get_mut(rid) {
                        *st = VoiceState::default();
                    }
                }
            }

            let Some(voice) = self.voices.get_mut(voice_idx) else {
                continue;
            };
            voice.in_use = true;
            voice.id = id;
            voice.last_play_state = voice.current_play_state;
            voice.current_play_state = match play_state_raw {
                0 => ServerPlayState::Started,
                1 => {
                    if voice.current_play_state == ServerPlayState::Stopped {
                        ServerPlayState::Stopped
                    } else {
                        ServerPlayState::RequestStop
                    }
                }
                2 => ServerPlayState::Paused,
                _ => voice.current_play_state,
            };
            voice.sample_format = sample_format;
            voice.sample_rate = sample_rate;
            voice.priority = priority;
            voice.sort_order = sort_order;
            voice.channel_count = channel_count;
            voice.pitch = pitch;
            voice.volume = volume;
            voice.biquads = biquads;
            voice.wave_buffer_count = wave_buffer_count;
            voice.wave_buffer_index = wave_buffer_index % MAX_WAVE_BUFFERS;
            voice.src_data_address = src_data_address;
            voice.src_data_size = src_data_size;
            voice.mix_id = mix_id;
            voice.splitter_id = if rev >= 2 {
                splitter_id
            } else {
                UNUSED_SPLITTER_ID
            };
            voice.channel_resource_ids = ch_res_ids;

            if rev >= 5 {
                let flush = u32::from(entry.get(flush_off).copied().unwrap_or(0));
                voice.flush_buffer_count = voice.flush_buffer_count.saturating_add(flush);
            }
            if entry.get(clear_drop_off).copied().unwrap_or(0) != 0 {
                voice.voice_dropped = false;
            }
            let flags = entry.get(flags_off).copied().unwrap_or(0);
            voice.reset_played_at_loop = rev >= 5 && (flags & 0b01) != 0;
            voice.skip_pitch_and_src = rev >= 5 && (flags & 0b10) != 0;
            voice.src_quality = SrcQuality::from_u8(entry.get(src_qual_off).copied().unwrap_or(0));

            let primary_rid = ch_res_ids.first().copied().unwrap_or(0);
            let primary_valid = self
                .voice_states
                .get(primary_rid)
                .map_or([false; MAX_WAVE_BUFFERS], |st| st.wave_buffer_valid);

            for (wb_idx, wb) in voice.wavebuffers.iter_mut().enumerate() {
                let off = wb_base.saturating_add(wb_idx.saturating_mul(WAVE_BUFFER_INTERNAL_SIZE));
                let sent = entry.get(off.saturating_add(0x1A)).copied().unwrap_or(1) != 0;
                if !primary_valid.get(wb_idx).copied().unwrap_or(false) && wb.sent_to_dsp {
                    wb.address = 0;
                    wb.size = 0;
                }
                if !sent {
                    let start_off = read_i32_le(entry, off.saturating_add(0x10)).unwrap_or(0);
                    let end_off = read_i32_le(entry, off.saturating_add(0x14)).unwrap_or(0);
                    if start_off >= 0 && end_off >= 0 {
                        wb.address = read_u64_le(entry, off).unwrap_or(0);
                        wb.size = read_u64_le(entry, off.saturating_add(0x08)).unwrap_or(0);
                        wb.start_offset = u32::try_from(start_off).unwrap_or(0);
                        wb.end_offset = u32::try_from(end_off).unwrap_or(0);
                        wb.loop_enabled =
                            entry.get(off.saturating_add(0x18)).copied().unwrap_or(0) != 0;
                        wb.stream_ended =
                            entry.get(off.saturating_add(0x19)).copied().unwrap_or(0) != 0;
                        wb.sent_to_dsp = false;
                        wb.context_address = if rev >= 2 {
                            read_u64_le(entry, off.saturating_add(0x20)).unwrap_or(0)
                        } else {
                            0
                        };
                        wb.context_size = read_u64_le(entry, off.saturating_add(0x28)).unwrap_or(0);
                        if rev < 8 {
                            // WaveBufferVersion1 ignores loop_count/loop_start/loop_end from guest
                            // input and loops the full [start_offset, end_offset) span infinitely
                            // when `loop_enabled` is set (mirrors Vibeden PcmInt16/Adpcm V1).
                            wb.loop_start_offset = wb.start_offset;
                            wb.loop_end_offset = wb.end_offset;
                            wb.loop_count = if wb.loop_enabled { -1 } else { 0 };
                        } else {
                            wb.loop_count =
                                read_i32_le(entry, off.saturating_add(0x1C)).unwrap_or(0);
                            wb.loop_start_offset =
                                read_u32_le(entry, off.saturating_add(0x30)).unwrap_or(0);
                            wb.loop_end_offset =
                                read_u32_le(entry, off.saturating_add(0x34)).unwrap_or(0);
                        }
                    }
                }
            }

            if is_new {
                voice.is_new = true;
            }
            let out_off = out_base.saturating_add(i.saturating_mul(VOICE_OUT_SIZE));
            if is_new || voice.is_new {
                write_u64_le(out, out_off, 0);
                write_u32_le(out, out_off.saturating_add(0x08), 0);
                write_u8(out, out_off.saturating_add(0x0C), 0);
            } else if let Some(st) = self.voice_states.get(primary_rid) {
                write_u64_le(out, out_off, st.played_sample_count);
                write_u32_le(out, out_off.saturating_add(0x08), st.wave_buffers_consumed);
                write_u8(
                    out,
                    out_off.saturating_add(0x0C),
                    u8::from(voice.voice_dropped),
                );
            }
        }
    }

    fn update_effects(
        &mut self,
        section: &[u8],
        renderer_active: bool,
        out_stride: usize,
        out: &mut [u8],
        out_base: usize,
    ) {
        for (i, eff) in self.effects.iter_mut().enumerate() {
            let base = i.saturating_mul(EFFECT_IN_SIZE);
            let Some(entry) = section.get(base..base.saturating_add(EFFECT_IN_SIZE)) else {
                break;
            };
            let kind = EffectKind::from_u8(entry.first().copied().unwrap_or(0));
            let is_new = entry.get(0x01).copied().unwrap_or(0) != 0;
            let enabled = entry.get(0x02).copied().unwrap_or(0) != 0;
            let mix_id = read_i32_le(entry, 0x04).unwrap_or(UNUSED_MIX_ID);
            let process_order = read_i32_le(entry, 0x18).unwrap_or(-1);

            if eff.kind != kind || is_new {
                *eff = EffectInfo::default();
                eff.kind = kind;
                eff.was_new = true;
            }
            eff.enabled = enabled;
            eff.mix_id = mix_id;
            eff.process_order = process_order;
            if let Some(spec) = entry.get(0x20..0xC0) {
                eff.specific.copy_from_slice(spec);
            }

            let out_state = if renderer_active {
                if eff.usage_enabled || eff.was_new {
                    EFFECT_OUT_USED
                } else {
                    EFFECT_OUT_REMOVED
                }
            } else if eff.was_new {
                EFFECT_OUT_USED
            } else {
                EFFECT_OUT_REMOVED
            };
            let out_off = out_base.saturating_add(i.saturating_mul(out_stride));
            write_u8(out, out_off, out_state);
        }
    }

    fn update_splitters(&mut self, section: &[u8], rev: u32) {
        if self.splitters.is_empty() || self.splitter_dests.is_empty() {
            return;
        }
        if section.len() < SPLITTER_HEADER_SIZE {
            return;
        }
        let magic = read_u32_le(section, 0x00).unwrap_or(0);
        if magic != SPLITTER_HEADER_MAGIC {
            return;
        }
        let info_count =
            usize::try_from(read_i32_le(section, 0x04).unwrap_or(0).max(0)).unwrap_or(0);
        let dest_count =
            usize::try_from(read_i32_le(section, 0x08).unwrap_or(0).max(0)).unwrap_or(0);

        let mut offset = SPLITTER_HEADER_SIZE;
        let compat_max = if rev < 5 {
            self.splitter_dests
                .len()
                .checked_div(self.splitters.len())
                .unwrap_or(0)
        } else {
            usize::MAX
        };

        for _ in 0..info_count {
            if offset.saturating_add(0x10) > section.len() {
                break;
            }
            if read_u32_le(section, offset).unwrap_or(0) != SPLITTER_INFO_MAGIC {
                continue;
            }
            let id = read_i32_le(section, offset.saturating_add(0x04)).unwrap_or(-1);
            let Ok(idx) = usize::try_from(id) else {
                break;
            };
            let Some(sp) = self.splitters.get_mut(idx) else {
                break;
            };
            sp.sample_rate = read_u32_le(section, offset.saturating_add(0x08)).unwrap_or(48_000);
            let raw_dest_count =
                usize::try_from(read_u32_le(section, offset.saturating_add(0x0C)).unwrap_or(0))
                    .unwrap_or(0);
            let capped_count = raw_dest_count
                .min(compat_max)
                .min(self.splitter_dests.len());
            sp.destinations.clear();
            let ids_base = offset.saturating_add(0x10);
            for d in 0..capped_count {
                let did = usize::try_from(
                    read_u32_le(section, ids_base.saturating_add(d.saturating_mul(4)))
                        .unwrap_or(u32::MAX),
                )
                .unwrap_or(usize::MAX);
                if did < self.splitter_dests.len() {
                    sp.destinations.push(did);
                }
            }
            // Matches Vibeden `SplitterInfo::Update`: `0x10 + 3*4 + destination_count*4`.
            offset = offset
                .saturating_add(0x1C)
                .saturating_add(raw_dest_count.saturating_mul(4));
        }

        let (dest_stride, in_use_off, reset_off) = if rev >= 15 {
            (SPLITTER_DEST_V2B_SIZE, 0x9C_usize, 0x9D_usize)
        } else if rev >= 12 {
            (SPLITTER_DEST_V2A_SIZE, 0x84_usize, 0x85_usize)
        } else {
            (SPLITTER_DEST_V1_SIZE, 0x6C_usize, 0x6D_usize)
        };

        for _ in 0..dest_count {
            let Some(entry) = section.get(offset..offset.saturating_add(dest_stride)) else {
                break;
            };
            if read_u32_le(entry, 0x00).unwrap_or(0) != SPLITTER_DEST_MAGIC {
                offset = offset.saturating_add(dest_stride);
                continue;
            }
            let id = read_i32_le(entry, 0x04).unwrap_or(-1);
            if let Ok(idx) = usize::try_from(id)
                && let Some(dest) = self.splitter_dests.get_mut(idx)
            {
                let in_use = entry.get(in_use_off).copied().unwrap_or(0) != 0;
                let reset_prev = rev >= 13 && entry.get(reset_off).copied().unwrap_or(0) != 0;
                let mix_id = read_i32_le(entry, 0x68).unwrap_or(UNUSED_MIX_ID);
                if !dest.in_use && in_use {
                    dest.prev_mix_volumes = [0.0; MAX_MIX_BUFFERS];
                }
                dest.in_use = in_use;
                dest.mix_id = mix_id;
                for ch in 0..MAX_MIX_BUFFERS {
                    let vol = sanitize_finite(
                        read_f32_le(entry, 0x08_usize.saturating_add(ch.saturating_mul(4)))
                            .unwrap_or(0.0),
                    );
                    if let Some(dst) = dest.mix_volumes.get_mut(ch) {
                        *dst = vol;
                    }
                }
                if reset_prev {
                    dest.prev_mix_volumes = dest.mix_volumes;
                }
            }
            offset = offset.saturating_add(dest_stride);
        }
    }

    fn update_mixes(&mut self, section: &[u8], rev: u32) {
        let dirty_mode = rev >= 7;
        let (mix_count, entries_base) = if dirty_mode {
            if section.len() < MIX_DIRTY_HEADER_SIZE {
                return;
            }
            let cnt = usize::try_from(read_i32_le(section, 0x04).unwrap_or(0).max(0))
                .unwrap_or(0)
                .min(self.mixes.len());
            (cnt, MIX_DIRTY_HEADER_SIZE)
        } else {
            (self.mixes.len(), 0)
        };

        for i in 0..mix_count {
            let base = entries_base.saturating_add(i.saturating_mul(MIX_IN_SIZE));
            let Some(entry) = section.get(base..base.saturating_add(MIX_IN_SIZE)) else {
                break;
            };
            let mix_id = if dirty_mode {
                read_i32_le(entry, 0x010).unwrap_or(-1)
            } else {
                i32::try_from(i).unwrap_or(-1)
            };
            let Ok(idx) = usize::try_from(mix_id) else {
                continue;
            };
            let Some(mix) = self.mixes.get_mut(idx) else {
                continue;
            };
            let in_use = entry.get(0x00C).copied().unwrap_or(0) != 0;
            mix.in_use = in_use;
            if !in_use {
                mix.effect_order.clear();
                continue;
            }
            mix.mix_id = mix_id;
            mix.volume = sanitize_finite(read_f32_le(entry, 0x000).unwrap_or(1.0));
            mix.sample_rate = read_u32_le(entry, 0x004).unwrap_or(self.sample_rate);
            mix.buffer_count = usize::try_from(read_u32_le(entry, 0x008).unwrap_or(0))
                .unwrap_or(0)
                .min(MAX_MIX_BUFFERS);
            mix.dst_mix_id = read_i32_le(entry, 0x924).unwrap_or(UNUSED_MIX_ID);
            mix.dst_splitter_id = if rev >= 2 {
                read_i32_le(entry, 0x928).unwrap_or(UNUSED_SPLITTER_ID)
            } else {
                UNUSED_SPLITTER_ID
            };
            for r in 0..MAX_MIX_BUFFERS {
                for c in 0..MAX_MIX_BUFFERS {
                    let off = 0x024_usize.saturating_add(
                        r.saturating_mul(MAX_MIX_BUFFERS)
                            .saturating_add(c)
                            .saturating_mul(4),
                    );
                    let vol = sanitize_finite(read_f32_le(entry, off).unwrap_or(0.0));
                    if let Some(row) = mix.mix_volumes.get_mut(r)
                        && let Some(cell) = row.get_mut(c)
                    {
                        *cell = vol;
                    }
                }
            }
        }

        // Refresh effect processing order per mix and topological mix order + buffer offsets.
        for mix in &mut self.mixes {
            mix.effect_order.clear();
            if !mix.in_use {
                continue;
            }
            let mut pairs: Vec<(i32, usize)> = self
                .effects
                .iter()
                .enumerate()
                .filter(|(_, e)| e.mix_id == mix.mix_id && e.process_order >= 0)
                .map(|(idx, e)| (e.process_order, idx))
                .collect();
            pairs.sort_unstable_by_key(|&(ord, idx)| (ord, idx));
            mix.effect_order
                .extend(pairs.into_iter().map(|(_, idx)| idx));
        }

        self.sort_mixes_and_assign_offsets();
    }

    fn sort_mixes_and_assign_offsets(&mut self) {
        let count = self.mixes.len();
        let mut distances = vec![i32::MIN; count];
        for i in 0..count {
            let Some(m) = self.mixes.get(i) else {
                continue;
            };
            if !m.in_use {
                continue;
            }
            let dist = self.compute_distance_to_final(i, 0, count);
            if let Some(slot) = distances.get_mut(i) {
                *slot = dist;
            }
        }
        self.sorted_mix_indices.clear();
        self.sorted_mix_indices.extend(0..count);
        // Process mixes farthest from FinalMix first so submixes feed downstream mixes before FinalMix.
        self.sorted_mix_indices.sort_by(|&a, &b| {
            let da = distances.get(a).copied().unwrap_or(i32::MIN);
            let db = distances.get(b).copied().unwrap_or(i32::MIN);
            db.cmp(&da).then_with(|| b.cmp(&a))
        });

        let mut offset = 0_usize;
        for &idx in &self.sorted_mix_indices {
            if let Some(mix) = self.mixes.get_mut(idx)
                && mix.in_use
            {
                mix.buffer_offset = offset;
                offset = offset.saturating_add(mix.buffer_count);
            }
        }
        let needed_slots = offset
            .max(self.mix_buffer_count)
            .saturating_add(MAX_CHANNELS);
        let needed_samples = needed_slots.saturating_mul(self.sample_count);
        if self.mix_buffers.len() < needed_samples {
            self.mix_buffers.resize(needed_samples, 0);
        }
    }

    fn compute_distance_to_final(&self, mix_idx: usize, depth: usize, limit: usize) -> i32 {
        if mix_idx == 0 {
            return 0;
        }
        if depth >= limit {
            return i32::MIN;
        }
        let Some(mix) = self.mixes.get(mix_idx) else {
            return i32::MIN;
        };
        if mix.dst_mix_id != UNUSED_MIX_ID {
            if let Ok(dst) = usize::try_from(mix.dst_mix_id)
                && dst < self.mixes.len()
            {
                let d = self.compute_distance_to_final(dst, depth.saturating_add(1), limit);
                if d != i32::MIN {
                    return d.saturating_add(1);
                }
            }
            return i32::MIN;
        }
        if mix.dst_splitter_id != UNUSED_SPLITTER_ID
            && let Ok(sp_idx) = usize::try_from(mix.dst_splitter_id)
            && let Some(sp) = self.splitters.get(sp_idx)
        {
            let mut best = i32::MIN;
            for &did in &sp.destinations {
                if let Some(dest) = self.splitter_dests.get(did)
                    && dest.in_use
                    && let Ok(dst) = usize::try_from(dest.mix_id)
                    && dst < self.mixes.len()
                {
                    let d = self.compute_distance_to_final(dst, depth.saturating_add(1), limit);
                    if d != i32::MIN {
                        best = best.max(d.saturating_add(1));
                    }
                }
            }
            return best;
        }
        i32::MIN
    }

    fn update_sinks(&mut self, section: &[u8], out: &mut [u8], out_base: usize) {
        for (i, sink) in self.sinks.iter_mut().enumerate() {
            let base = i.saturating_mul(SINK_IN_SIZE);
            let Some(entry) = section.get(base..base.saturating_add(SINK_IN_SIZE)) else {
                break;
            };
            let kind = SinkKind::from_u8(entry.first().copied().unwrap_or(0));
            let in_use = entry.get(0x001).copied().unwrap_or(0) != 0;
            if sink.kind != kind {
                *sink = SinkInfo::default();
                sink.kind = kind;
            }
            let out_off = out_base.saturating_add(i.saturating_mul(SINK_OUT_SIZE));
            match kind {
                SinkKind::Device => {
                    let downmix_enabled = entry.get(0x12B).copied().unwrap_or(0) != 0;
                    let downmix_coeff = [
                        sanitize_finite(read_f32_le(entry, 0x12C).unwrap_or(1.0)),
                        sanitize_finite(read_f32_le(entry, 0x130).unwrap_or(0.707_106_77)),
                        sanitize_finite(read_f32_le(entry, 0x134).unwrap_or(0.0)),
                        sanitize_finite(read_f32_le(entry, 0x138).unwrap_or(0.707_106_77)),
                    ];
                    if sink.in_use != in_use {
                        sink.in_use = in_use;
                        sink.device_name = decode_cstr_256(entry.get(0x020..0x120).unwrap_or(&[]));
                        sink.input_count = usize::try_from(read_u32_le(entry, 0x120).unwrap_or(0))
                            .unwrap_or(0)
                            .min(MAX_CHANNELS);
                        for ch in 0..MAX_CHANNELS {
                            let b = entry
                                .get(0x124_usize.saturating_add(ch))
                                .copied()
                                .unwrap_or(0);
                            if let Some(dst) = sink.inputs.get_mut(ch) {
                                *dst = i8::from_le_bytes([b]);
                            }
                        }
                    }
                    sink.downmix_enabled = downmix_enabled;
                    sink.downmix_coeff = downmix_coeff;
                    write_u32_le(out, out_off, 0);
                }
                SinkKind::CircularBuffer => {
                    let circ_in_use = entry.get(0x042).copied().unwrap_or(0) != 0;
                    if sink.in_use != (in_use && circ_in_use) {
                        sink.in_use = in_use && circ_in_use;
                        sink.circ_address = read_u64_le(entry, 0x020).unwrap_or(0);
                        sink.circ_size = read_u32_le(entry, 0x028).unwrap_or(0);
                        sink.input_count = usize::try_from(read_u32_le(entry, 0x02C).unwrap_or(0))
                            .unwrap_or(0)
                            .min(MAX_CHANNELS);
                        sink.circ_sample_count = read_u32_le(entry, 0x030).unwrap_or(0);
                        for ch in 0..MAX_CHANNELS {
                            let b = entry
                                .get(0x03C_usize.saturating_add(ch))
                                .copied()
                                .unwrap_or(0);
                            if let Some(dst) = sink.inputs.get_mut(ch) {
                                *dst = i8::from_le_bytes([b]);
                            }
                        }
                    }
                    write_u32_le(out, out_off, sink.circ_last_pos2);
                }
                SinkKind::Invalid => {
                    sink.in_use = false;
                    write_u32_le(out, out_off, 0);
                }
            }
        }
    }

    fn render_frame(
        &mut self,
        device_volumes: [f32; 3],
        master_volume: f32,
        hle_mem: &mut dyn GuestMemoryAccess,
        sink: &Arc<dyn AudioPcmSink>,
    ) {
        self.mix_buffers.fill(0);

        // 1. Voices -> mix buffers
        self.diag.active_frames = self.diag.active_frames.saturating_add(1);
        self.render_voices(hle_mem);
        self.diag.peak_after_voices = self
            .diag
            .peak_after_voices
            .max(slice_peak_i32(&self.mix_buffers));

        // Update splitter destination previous volumes once all voices have mixed.
        for dest in &mut self.splitter_dests {
            if dest.need_update {
                dest.prev_mix_volumes = dest.mix_volumes;
                dest.need_update = false;
            }
        }

        // 2. SubMixes in topological order (skipping FinalMix id 0)
        let sorted = self.sorted_mix_indices.clone();
        for mix_idx in sorted {
            if mix_idx == 0 {
                continue;
            }
            let Some(mix) = self.mixes.get(mix_idx).cloned() else {
                continue;
            };
            if !mix.in_use {
                continue;
            }
            self.process_mix_effects(&mix, hle_mem);
            self.route_submix(&mix);
        }

        // 3. FinalMix (index 0): effects + master mix volume
        if let Some(final_mix) = self.mixes.first().cloned()
            && final_mix.in_use
        {
            self.process_mix_effects(&final_mix, hle_mem);
            self.scale_mix_volume(&final_mix);
            let fm_start = final_mix.buffer_offset.saturating_mul(self.sample_count);
            let fm_end =
                fm_start.saturating_add(final_mix.buffer_count.saturating_mul(self.sample_count));
            if let Some(fm_slice) = self.mix_buffers.get(fm_start..fm_end) {
                self.diag.peak_final_mix = self.diag.peak_final_mix.max(slice_peak_i32(fm_slice));
            }
        }

        // 4. Sinks -> HostAudioMixer / Guest CircularBuffer
        self.process_sinks(device_volumes, master_volume, hle_mem, sink);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "voice DSP pipeline decodes wavebuffers, resamples, filters, ramps volume, and routes to mix/splitter"
    )]
    fn render_voices(&mut self, hle_mem: &mut dyn GuestMemoryAccess) {
        let voice_count = self.voices.len();
        let scratch_base_slot = self
            .mix_buffers
            .len()
            .checked_div(self.sample_count)
            .unwrap_or(0)
            .saturating_sub(MAX_CHANNELS);

        for vidx in 0..voice_count {
            let should_run = {
                let Some(voice) = self.voices.get_mut(vidx) else {
                    continue;
                };
                if !voice.in_use
                    || voice.wave_buffer_count == 0
                    || voice.channel_count == 0
                    || voice.voice_dropped
                {
                    continue;
                }
                if voice.is_new {
                    for ch in 0..voice.channel_count {
                        let rid = voice.channel_resource_ids.get(ch).copied().unwrap_or(0);
                        if let Some(st) = self.voice_states.get_mut(rid) {
                            *st = VoiceState::default();
                        }
                        if let Some(res) = self.voice_resources.get_mut(rid) {
                            res.prev_mix_volumes = res.mix_volumes;
                        }
                    }
                    voice.prev_volume = voice.volume;
                    voice.is_new = false;
                }

                // Handle pending wavebuffer flush requests.
                if voice.flush_buffer_count > 0 {
                    let mut wi = voice.wave_buffer_index;
                    for _ in 0..voice
                        .flush_buffer_count
                        .min(u32::try_from(MAX_WAVE_BUFFERS).unwrap_or(4))
                    {
                        if let Some(wb) = voice.wavebuffers.get_mut(wi) {
                            wb.sent_to_dsp = true;
                        }
                        for ch in 0..voice.channel_count {
                            let rid = voice.channel_resource_ids.get(ch).copied().unwrap_or(0);
                            if let Some(st) = self.voice_states.get_mut(rid) {
                                if st.wave_buffer_index == wi {
                                    st.wave_buffer_index =
                                        st.wave_buffer_index.saturating_add(1) % MAX_WAVE_BUFFERS;
                                    st.wave_buffers_consumed =
                                        st.wave_buffers_consumed.saturating_add(1);
                                }
                                if let Some(slot) = st.wave_buffer_valid.get_mut(wi) {
                                    *slot = false;
                                }
                            }
                        }
                        wi = wi.saturating_add(1) % MAX_WAVE_BUFFERS;
                    }
                    voice.flush_buffer_count = 0;
                }

                match voice.current_play_state {
                    ServerPlayState::Started => {
                        self.diag.voices_started = self.diag.voices_started.saturating_add(1);
                        for (wi, wb) in voice.wavebuffers.iter_mut().enumerate() {
                            if !wb.sent_to_dsp {
                                for ch in 0..voice.channel_count {
                                    let rid =
                                        voice.channel_resource_ids.get(ch).copied().unwrap_or(0);
                                    if let Some(st) = self.voice_states.get_mut(rid)
                                        && let Some(slot) = st.wave_buffer_valid.get_mut(wi)
                                    {
                                        *slot = true;
                                    }
                                }
                                wb.sent_to_dsp = true;
                            }
                        }
                        voice.was_playing = false;
                        let primary_rid = voice.channel_resource_ids.first().copied().unwrap_or(0);
                        self.voice_states
                            .get(primary_rid)
                            .is_some_and(|st| st.wave_buffer_valid.iter().any(|&v| v))
                    }
                    ServerPlayState::Stopped | ServerPlayState::Paused => {
                        voice.was_playing = voice.last_play_state == ServerPlayState::Started;
                        false
                    }
                    ServerPlayState::RequestStop => {
                        for (wi, wb) in voice.wavebuffers.iter_mut().enumerate() {
                            wb.sent_to_dsp = true;
                            for ch in 0..voice.channel_count {
                                let rid = voice.channel_resource_ids.get(ch).copied().unwrap_or(0);
                                if let Some(st) = self.voice_states.get_mut(rid) {
                                    if st.wave_buffer_valid.get(wi).copied().unwrap_or(false) {
                                        st.wave_buffer_index =
                                            st.wave_buffer_index.saturating_add(1)
                                                % MAX_WAVE_BUFFERS;
                                        st.wave_buffers_consumed =
                                            st.wave_buffers_consumed.saturating_add(1);
                                    }
                                    if let Some(slot) = st.wave_buffer_valid.get_mut(wi) {
                                        *slot = false;
                                    }
                                }
                            }
                        }
                        for ch in 0..voice.channel_count {
                            let rid = voice.channel_resource_ids.get(ch).copied().unwrap_or(0);
                            if let Some(st) = self.voice_states.get_mut(rid) {
                                st.offset = 0;
                                st.played_sample_count = 0;
                                st.adpcm_context = AdpcmContext::default();
                                st.sample_history = [0; RESAMPLE_HISTORY_TAPS];
                                st.fraction_q15 = 0;
                            }
                        }
                        voice.current_play_state = ServerPlayState::Stopped;
                        voice.was_playing = voice.last_play_state == ServerPlayState::Started;
                        false
                    }
                }
            };

            if !should_run {
                if let Some(voice) = self.voices.get_mut(vidx)
                    && voice.was_playing
                {
                    voice.prev_volume = 0.0;
                }
                continue;
            }

            let Some(voice_snap) = self.voices.get(vidx).cloned() else {
                continue;
            };
            self.diag.voices_ran = self.diag.voices_ran.saturating_add(1);
            self.diag.fmt_mask |= match voice_snap.sample_format {
                SampleFormat::PcmInt8 => 1,
                SampleFormat::PcmInt16 => 2,
                SampleFormat::PcmFloat => 4,
                SampleFormat::Adpcm => 8,
                SampleFormat::Invalid => 0,
            };

            // Pre-load ADPCM coefficients once per voice (16 x i16 = 32 bytes).
            let mut adpcm_coeffs = [0_i16; 16];
            if voice_snap.sample_format == SampleFormat::Adpcm && voice_snap.src_data_address != 0 {
                let mut coeff_bytes = [0_u8; 32];
                let read_len = usize::try_from(voice_snap.src_data_size.min(32)).unwrap_or(32);
                if let Some(dst) = coeff_bytes.get_mut(..read_len)
                    && hle_mem
                        .read_bytes(GuestVAddr::new(voice_snap.src_data_address), dst)
                        .is_ok()
                {
                    for (ci, slot) in adpcm_coeffs.iter_mut().enumerate() {
                        *slot = read_i16_le(&coeff_bytes, ci.saturating_mul(2)).unwrap_or(0);
                    }
                }
            }

            for ch in 0..voice_snap.channel_count {
                let rid = voice_snap
                    .channel_resource_ids
                    .get(ch)
                    .copied()
                    .unwrap_or(0);
                let scratch_slot = scratch_base_slot.saturating_add(ch);
                let scratch_start = scratch_slot.saturating_mul(self.sample_count);
                let scratch_end = scratch_start.saturating_add(self.sample_count);
                if scratch_end > self.mix_buffers.len() {
                    continue;
                }

                // 1. Decode + resample voice channel into scratch mix buffer.
                self.decode_voice_channel(
                    &voice_snap,
                    rid,
                    ch,
                    &adpcm_coeffs,
                    scratch_start,
                    hle_mem,
                );
                if let Some(buf) = self.mix_buffers.get(scratch_start..scratch_end) {
                    self.diag.peak_decoded = self.diag.peak_decoded.max(slice_peak_i32(buf));
                }

                if !voice_snap.has_any_connection() {
                    continue;
                }

                // 2. Per-voice Biquad filters (up to 2).
                for (fidx, bq) in voice_snap.biquads.iter().enumerate() {
                    if !bq.enabled {
                        continue;
                    }
                    let needs_init = !voice_snap
                        .biquad_initialized
                        .get(fidx)
                        .copied()
                        .unwrap_or(false);
                    if let Some(st) = self.voice_states.get_mut(rid)
                        && let Some(bq_st) = st.biquad_states.get_mut(fidx)
                        && let Some(buf) = self.mix_buffers.get_mut(scratch_start..scratch_end)
                    {
                        if needs_init {
                            *bq_st = BiquadState::default();
                        }
                        apply_biquad_in_place(buf, *bq, bq_st);
                    }
                }

                // 3. Per-voice VolumeRamp in-place on scratch buffer.
                if let Some(buf) = self.mix_buffers.get_mut(scratch_start..scratch_end) {
                    apply_volume_ramp_in_place(buf, voice_snap.prev_volume, voice_snap.volume);
                    self.diag.peak_post_vol = self.diag.peak_post_vol.max(slice_peak_i32(buf));
                }

                // 4. MixRamp into target mix buffer(s) or splitter destinations.
                if voice_snap.mix_id != UNUSED_MIX_ID {
                    self.diag.direct_routes = self.diag.direct_routes.saturating_add(1);
                    if let Ok(mix_idx) = usize::try_from(voice_snap.mix_id)
                        && let Some(mix_info) = self.mixes.get(mix_idx)
                        && mix_info.in_use
                        && let Some(res) = self.voice_resources.get(rid)
                    {
                        let dst_offset = mix_info.buffer_offset;
                        let dst_count = mix_info.buffer_count;
                        let cur_vols = res.mix_volumes;
                        let prev_vols = res.prev_mix_volumes;
                        for b in 0..dst_count {
                            let cur = cur_vols.get(b).copied().unwrap_or(0.0);
                            let prev = prev_vols.get(b).copied().unwrap_or(0.0);
                            self.mix_ramp_slot(
                                scratch_slot,
                                dst_offset.saturating_add(b),
                                prev,
                                cur,
                            );
                        }
                        if let Some(res_mut) = self.voice_resources.get_mut(rid) {
                            res_mut.prev_mix_volumes = res_mut.mix_volumes;
                        }
                    }
                } else if voice_snap.splitter_id != UNUSED_SPLITTER_ID
                    && let Ok(sp_idx) = usize::try_from(voice_snap.splitter_id)
                {
                    self.diag.splitter_routes = self.diag.splitter_routes.saturating_add(1);
                    let dest_list = self
                        .splitters
                        .get(sp_idx)
                        .map_or_else(Vec::new, |sp| sp.destinations.clone());
                    let mut pos = ch;
                    while let Some(&did) = dest_list.get(pos) {
                        if let Some(dest) = self.splitter_dests.get(did).cloned()
                            && dest.in_use
                            && let Ok(mix_idx) = usize::try_from(dest.mix_id)
                            && let Some(mix_info) = self.mixes.get(mix_idx)
                            && mix_info.in_use
                        {
                            let dst_offset = mix_info.buffer_offset;
                            let dst_count = mix_info.buffer_count;
                            for b in 0..dst_count {
                                let cur = dest.mix_volumes.get(b).copied().unwrap_or(0.0);
                                let prev = dest.prev_mix_volumes.get(b).copied().unwrap_or(0.0);
                                self.mix_ramp_slot(
                                    scratch_slot,
                                    dst_offset.saturating_add(b),
                                    prev,
                                    cur,
                                );
                            }
                            if let Some(dest_mut) = self.splitter_dests.get_mut(did) {
                                dest_mut.need_update = true;
                            }
                        }
                        pos = pos.saturating_add(voice_snap.channel_count.max(1));
                    }
                }
            }

            if let Some(voice) = self.voices.get_mut(vidx) {
                voice.prev_volume = voice.volume;
                voice.biquad_initialized[0] = voice.biquads[0].enabled;
                voice.biquad_initialized[1] = voice.biquads[1].enabled;
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "mirrors Vibeden DecodeFromWaveBuffers with loop/consumption state machine and Q15 resampling"
    )]
    fn decode_voice_channel(
        &mut self,
        voice: &VoiceInfo,
        rid: usize,
        channel: usize,
        adpcm_coeffs: &[i16; 16],
        out_start: usize,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) {
        let out_len = self.sample_count;
        let out_end = out_start.saturating_add(out_len);
        if let Some(dst) = self.mix_buffers.get_mut(out_start..out_end) {
            dst.fill(0);
        }
        let Some(mut st) = self.voice_states.get(rid).cloned() else {
            return;
        };
        if voice.sample_rate == 0 || voice.pitch <= 0.0 {
            return;
        }

        let rate_ratio =
            (f64::from(voice.sample_rate) / f64::from(self.sample_rate)) * f64::from(voice.pitch);
        if !rate_ratio.is_finite() || rate_ratio <= 0.0 {
            return;
        }
        let max_ratio_q15 = 64.0 * 32_768.0;
        let ratio_scaled = (rate_ratio * 32_768.0).clamp(1.0, max_ratio_q15);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to finite positive 1.0..=2_097_152.0 which fits in i64"
        )]
        let step_q15 = ratio_scaled as i64;

        let skip_src = voice.skip_pitch_and_src;
        let samples_to_read_i64 = if skip_src {
            i64::try_from(out_len).unwrap_or(0)
        } else {
            let total_q15 = st
                .fraction_q15
                .saturating_add(i64::try_from(out_len).unwrap_or(0).saturating_mul(step_q15));
            total_q15 >> FRAC_BITS
        };
        let samples_to_read = usize::try_from(samples_to_read_i64.max(0)).unwrap_or(0);
        let history_taps = if skip_src { 0 } else { RESAMPLE_HISTORY_TAPS };
        if history_taps.saturating_add(samples_to_read) > self.temp_pcm.len() {
            return;
        }

        if !skip_src && let Some(hist_dst) = self.temp_pcm.get_mut(..RESAMPLE_HISTORY_TAPS) {
            hist_dst.copy_from_slice(&st.sample_history);
        }

        let mut temp_pos = history_taps;
        let mut samples_read = 0_usize;

        while samples_read < samples_to_read {
            if st.wave_buffer_index >= MAX_WAVE_BUFFERS {
                st.wave_buffer_index = 0;
                st.wave_buffers_consumed = u32::try_from(MAX_WAVE_BUFFERS).unwrap_or(4);
                st.wave_buffer_valid = [false; MAX_WAVE_BUFFERS];
                break;
            }
            if !st
                .wave_buffer_valid
                .get(st.wave_buffer_index)
                .copied()
                .unwrap_or(false)
            {
                break;
            }
            let Some(&wb) = voice.wavebuffers.get(st.wave_buffer_index) else {
                break;
            };

            if st.offset == 0
                && voice.sample_format == SampleFormat::Adpcm
                && wb.context_address != 0
                && wb.context_size >= 6
            {
                let mut ctx_bytes = [0_u8; 6];
                if hle_mem
                    .read_bytes(GuestVAddr::new(wb.context_address), &mut ctx_bytes)
                    .is_ok()
                {
                    st.adpcm_context = AdpcmContext {
                        header: read_u16_le(&ctx_bytes, 0).unwrap_or(0),
                        yn0: read_i16_le(&ctx_bytes, 2).unwrap_or(0),
                        yn1: read_i16_le(&ctx_bytes, 4).unwrap_or(0),
                    };
                }
            }

            let (start_off, end_off) = if wb.loop_enabled
                && st.loop_count > 0
                && wb.loop_start_offset <= wb.loop_end_offset
                && wb.loop_end_offset > 0
            {
                (wb.loop_start_offset, wb.loop_end_offset)
            } else {
                (wb.start_offset, wb.end_offset)
            };

            let remain_req = samples_to_read.saturating_sub(samples_read);
            let decoded = match voice.sample_format {
                SampleFormat::PcmInt16 => decode_pcm_i16(
                    hle_mem,
                    &mut self.scratch_bytes,
                    self.temp_pcm.get_mut(temp_pos..).unwrap_or(&mut []),
                    wb.address,
                    wb.size,
                    start_off,
                    end_off,
                    st.offset,
                    voice.channel_count,
                    channel,
                    remain_req,
                ),
                SampleFormat::PcmFloat => decode_pcm_f32(
                    hle_mem,
                    &mut self.scratch_bytes,
                    self.temp_pcm.get_mut(temp_pos..).unwrap_or(&mut []),
                    wb.address,
                    wb.size,
                    start_off,
                    end_off,
                    st.offset,
                    voice.channel_count,
                    channel,
                    remain_req,
                ),
                SampleFormat::PcmInt8 => decode_pcm_i8(
                    hle_mem,
                    &mut self.scratch_bytes,
                    self.temp_pcm.get_mut(temp_pos..).unwrap_or(&mut []),
                    wb.address,
                    wb.size,
                    start_off,
                    end_off,
                    st.offset,
                    voice.channel_count,
                    channel,
                    remain_req,
                ),
                SampleFormat::Adpcm => decode_adpcm(
                    hle_mem,
                    &mut self.scratch_bytes,
                    self.temp_pcm.get_mut(temp_pos..).unwrap_or(&mut []),
                    wb.address,
                    wb.size,
                    start_off,
                    end_off,
                    st.offset,
                    remain_req,
                    adpcm_coeffs,
                    &mut st.adpcm_context,
                ),
                SampleFormat::Invalid => 0,
            };

            st.played_sample_count = st
                .played_sample_count
                .saturating_add(u64::try_from(decoded).unwrap_or(0));
            self.diag.decoded_samples = self
                .diag
                .decoded_samples
                .saturating_add(u64::try_from(decoded).unwrap_or(0));
            samples_read = samples_read.saturating_add(decoded);
            temp_pos = temp_pos.saturating_add(decoded);
            st.offset = st
                .offset
                .saturating_add(u32::try_from(decoded).unwrap_or(0));

            let span_len = end_off.saturating_sub(start_off);
            if decoded > 0 && st.offset < span_len {
                continue;
            }

            st.offset = 0;
            if wb.loop_enabled {
                st.loop_count = st.loop_count.saturating_add(1);
                if wb.loop_count >= 0 && (st.loop_count > wb.loop_count || decoded == 0) {
                    end_wave_buffer(&mut st, wb.stream_ended);
                }
                if decoded == 0 {
                    break;
                }
                if voice.reset_played_at_loop {
                    st.played_sample_count = 0;
                }
            } else {
                end_wave_buffer(&mut st, wb.stream_ended);
            }
        }

        // Zero-pad starved tail.
        let tail_end = history_taps.saturating_add(samples_to_read);
        if let Some(tail) = self.temp_pcm.get_mut(temp_pos..tail_end) {
            tail.fill(0);
        }

        // Resample into `self.mix_buffers[out_start..out_end]`.
        if let Some(out_slice) = self.mix_buffers.get_mut(out_start..out_end) {
            if skip_src {
                let copy_n = samples_read.min(out_slice.len());
                for i in 0..copy_n {
                    if let (Some(dst), Some(&src)) = (out_slice.get_mut(i), self.temp_pcm.get(i)) {
                        *dst = i32::from(src);
                    }
                }
            } else {
                resample_q15(
                    out_slice,
                    &self.temp_pcm,
                    step_q15,
                    &mut st.fraction_q15,
                    voice.src_quality,
                );
                let hist_end = samples_to_read.saturating_add(RESAMPLE_HISTORY_TAPS);
                if let Some(src_hist) = self.temp_pcm.get(samples_to_read..hist_end) {
                    st.sample_history.copy_from_slice(src_hist);
                }
            }
        }

        if let Some(slot) = self.voice_states.get_mut(rid) {
            *slot = st;
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all Horizon OS AudioRenderer effect kinds in mix processing order"
    )]
    fn process_mix_effects(&mut self, mix: &MixInfo, hle_mem: &mut dyn GuestMemoryAccess) {
        for &eidx in &mix.effect_order {
            let Some(eff) = self.effects.get(eidx).cloned() else {
                continue;
            };
            let base_slot = mix.buffer_offset;
            match eff.kind {
                EffectKind::BufferMixer => {
                    if eff.enabled {
                        let mix_count =
                            usize::try_from(read_u32_le(&eff.specific, 0x90).unwrap_or(0))
                                .unwrap_or(0)
                                .min(MAX_MIX_BUFFERS);
                        for i in 0..mix_count {
                            let vol = sanitize_finite(
                                read_f32_le(
                                    &eff.specific,
                                    0x30_usize.saturating_add(i.saturating_mul(4)),
                                )
                                .unwrap_or(0.0),
                            );
                            if vol == 0.0 {
                                continue;
                            }
                            let in_b = eff.specific.get(i).copied().unwrap_or(0);
                            let out_b = eff
                                .specific
                                .get(0x18_usize.saturating_add(i))
                                .copied()
                                .unwrap_or(0);
                            if let (Ok(in_off), Ok(out_off)) = (
                                usize::try_from(i8::from_le_bytes([in_b])),
                                usize::try_from(i8::from_le_bytes([out_b])),
                            ) {
                                self.mix_slot_const(
                                    base_slot.saturating_add(in_off),
                                    base_slot.saturating_add(out_off),
                                    vol,
                                );
                            }
                        }
                    }
                }
                EffectKind::BiquadFilter => {
                    // Check V1 vs V2 layout by inspecting channel_count bounds:
                    // V1 has channel_count at 0x16 (1..=6), V2 has padding=0 at 0x0C..0x10 and channel_count at 0x24.
                    let v2_ch = eff.specific.get(0x24).copied().unwrap_or(0);
                    let v1_ch = eff.specific.get(0x16).copied().unwrap_or(0);
                    let is_v2 =
                        v2_ch > 0 && v2_ch <= 6 && read_u32_le(&eff.specific, 0x0C) == Some(0);
                    let (ch_count, param_state, bq) = if is_v2 {
                        let param_st = eff.specific.get(0x25).copied().unwrap_or(2);
                        let b = [
                            f64::from(sanitize_finite(
                                read_f32_le(&eff.specific, 0x10).unwrap_or(0.0),
                            )),
                            f64::from(sanitize_finite(
                                read_f32_le(&eff.specific, 0x14).unwrap_or(0.0),
                            )),
                            f64::from(sanitize_finite(
                                read_f32_le(&eff.specific, 0x18).unwrap_or(0.0),
                            )),
                        ];
                        let a = [
                            f64::from(sanitize_finite(
                                read_f32_le(&eff.specific, 0x1C).unwrap_or(0.0),
                            )),
                            f64::from(sanitize_finite(
                                read_f32_le(&eff.specific, 0x20).unwrap_or(0.0),
                            )),
                        ];
                        (
                            usize::from(v2_ch).min(MAX_CHANNELS),
                            param_st,
                            BiquadParam {
                                enabled: eff.enabled,
                                b,
                                a,
                            },
                        )
                    } else {
                        const Q14_INV: f64 = 1.0 / 16_384.0;
                        let param_st = eff.specific.get(0x17).copied().unwrap_or(2);
                        let b = [
                            f64::from(read_i16_le(&eff.specific, 0x0C).unwrap_or(0)) * Q14_INV,
                            f64::from(read_i16_le(&eff.specific, 0x0E).unwrap_or(0)) * Q14_INV,
                            f64::from(read_i16_le(&eff.specific, 0x10).unwrap_or(0)) * Q14_INV,
                        ];
                        let a = [
                            f64::from(read_i16_le(&eff.specific, 0x12).unwrap_or(0)) * Q14_INV,
                            f64::from(read_i16_le(&eff.specific, 0x14).unwrap_or(0)) * Q14_INV,
                        ];
                        (
                            usize::from(v1_ch).min(MAX_CHANNELS),
                            param_st,
                            BiquadParam {
                                enabled: eff.enabled,
                                b,
                                a,
                            },
                        )
                    };
                    let needs_init = param_state == 0;
                    for c in 0..ch_count {
                        let in_b = eff.specific.get(c).copied().unwrap_or(0);
                        let out_b = eff
                            .specific
                            .get(0x06_usize.saturating_add(c))
                            .copied()
                            .unwrap_or(0);
                        let (Ok(in_off), Ok(out_off)) = (
                            usize::try_from(i8::from_le_bytes([in_b])),
                            usize::try_from(i8::from_le_bytes([out_b])),
                        ) else {
                            continue;
                        };
                        let src_slot = base_slot.saturating_add(in_off);
                        let dst_slot = base_slot.saturating_add(out_off);
                        if src_slot != dst_slot {
                            self.copy_mix_slot(src_slot, dst_slot);
                        }
                        if eff.enabled {
                            let start = dst_slot.saturating_mul(self.sample_count);
                            let end = start.saturating_add(self.sample_count);
                            if let Some(eff_mut) = self.effects.get_mut(eidx)
                                && let Some(bq_st) = eff_mut.biquad_states.get_mut(c)
                                && let Some(buf) = self.mix_buffers.get_mut(start..end)
                            {
                                if needs_init {
                                    *bq_st = BiquadState::default();
                                }
                                apply_biquad_in_place(buf, bq, bq_st);
                            }
                        }
                    }
                }
                EffectKind::Aux => {
                    self.process_aux_effect(base_slot, &eff, true, hle_mem);
                }
                EffectKind::Capture => {
                    self.process_aux_effect(base_slot, &eff, false, hle_mem);
                }
                EffectKind::Delay
                | EffectKind::Reverb
                | EffectKind::I3dl2Reverb
                | EffectKind::LightLimiter
                | EffectKind::Compressor => {
                    // Clean dry passthrough when input != output so audio chains never drop.
                    let ch_count = usize::from(read_u16_le(&eff.specific, 0x0E).unwrap_or(0))
                        .min(MAX_CHANNELS);
                    for c in 0..ch_count {
                        let in_b = eff.specific.get(c).copied().unwrap_or(0);
                        let out_b = eff
                            .specific
                            .get(0x06_usize.saturating_add(c))
                            .copied()
                            .unwrap_or(0);
                        if let (Ok(in_off), Ok(out_off)) = (
                            usize::try_from(i8::from_le_bytes([in_b])),
                            usize::try_from(i8::from_le_bytes([out_b])),
                        ) && in_off != out_off
                        {
                            self.copy_mix_slot(
                                base_slot.saturating_add(in_off),
                                base_slot.saturating_add(out_off),
                            );
                        }
                    }
                }
                EffectKind::Invalid => {}
            }
            if let Some(eff_mut) = self.effects.get_mut(eidx) {
                eff_mut.was_new = false;
                eff_mut.usage_enabled = eff_mut.enabled;
            }
        }
    }

    fn process_aux_effect(
        &mut self,
        base_slot: usize,
        eff: &EffectInfo,
        has_return: bool,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) {
        let mix_buf_count = usize::try_from(read_u32_le(&eff.specific, 0x30).unwrap_or(0))
            .unwrap_or(0)
            .min(MAX_MIX_BUFFERS);
        let count_max = read_u32_le(&eff.specific, 0x38).unwrap_or(0);
        let send_base = read_u64_le(&eff.specific, 0x40).unwrap_or(0);
        let return_base = read_u64_le(&eff.specific, 0x50).unwrap_or(0);
        if mix_buf_count == 0 || count_max == 0 || send_base == 0 {
            return;
        }
        let send_dsp_info = send_base.saturating_add(AUX_INFO_DSP_SIZE);
        let send_buf = send_base.saturating_add(AUX_BUFFER_INFO_SIZE);
        let return_dsp_info = return_base.saturating_add(AUX_INFO_DSP_SIZE);
        let return_buf = return_base.saturating_add(AUX_BUFFER_INFO_SIZE);

        if !eff.enabled {
            reset_aux_dsp_info(hle_mem, send_dsp_info);
            if has_return && return_base != 0 {
                reset_aux_dsp_info(hle_mem, return_dsp_info);
            }
            for i in 0..mix_buf_count {
                let in_b = eff.specific.get(i).copied().unwrap_or(0);
                let out_b = eff
                    .specific
                    .get(0x18_usize.saturating_add(i))
                    .copied()
                    .unwrap_or(0);
                if let (Ok(in_off), Ok(out_off)) = (
                    usize::try_from(i8::from_le_bytes([in_b])),
                    usize::try_from(i8::from_le_bytes([out_b])),
                ) && in_off != out_off
                {
                    self.copy_mix_slot(
                        base_slot.saturating_add(in_off),
                        base_slot.saturating_add(out_off),
                    );
                }
            }
            return;
        }

        let sc_u32 = u32::try_from(self.sample_count).unwrap_or(240);
        if has_return {
            self.diag.aux_calls = self.diag.aux_calls.saturating_add(1);
        }
        let mut write_offset = 0_u32;
        for i in 0..mix_buf_count {
            let is_last = i.saturating_add(1) == mix_buf_count;
            let next_offset = write_offset.saturating_add(sc_u32);
            let update_count = if is_last { next_offset } else { 0 };
            let in_b = eff.specific.get(i).copied().unwrap_or(0);
            let out_b = eff
                .specific
                .get(0x18_usize.saturating_add(i))
                .copied()
                .unwrap_or(0);
            if let Ok(in_off) = usize::try_from(i8::from_le_bytes([in_b])) {
                let start = base_slot
                    .saturating_add(in_off)
                    .saturating_mul(self.sample_count);
                let end = start.saturating_add(self.sample_count);
                if let Some(in_slice) = self.mix_buffers.get(start..end) {
                    write_aux_buffer_dsp(
                        hle_mem,
                        &mut self.scratch_bytes,
                        send_dsp_info,
                        send_buf,
                        count_max,
                        in_slice,
                        write_offset,
                        update_count,
                    );
                }
            }
            if has_return
                && return_base != 0
                && let Ok(out_off) = usize::try_from(i8::from_le_bytes([out_b]))
            {
                let start = base_slot
                    .saturating_add(out_off)
                    .saturating_mul(self.sample_count);
                let end = start.saturating_add(self.sample_count);
                if let Some(out_slice) = self.mix_buffers.get_mut(start..end) {
                    let read = read_aux_buffer_dsp(
                        hle_mem,
                        &mut self.scratch_bytes,
                        return_dsp_info,
                        return_buf,
                        count_max,
                        out_slice,
                        write_offset,
                        update_count,
                    );
                    if let Some(tail) = out_slice.get_mut(read..) {
                        tail.fill(0);
                    }
                    self.diag.aux_ret_peak = self.diag.aux_ret_peak.max(slice_peak_i32(out_slice));
                }
            }
            write_offset = next_offset;
        }
    }

    fn route_submix(&mut self, mix: &MixInfo) {
        if mix.dst_mix_id != UNUSED_MIX_ID {
            let Ok(dst_idx) = usize::try_from(mix.dst_mix_id) else {
                return;
            };
            let Some(dst_mix) = self.mixes.get(dst_idx) else {
                return;
            };
            if !dst_mix.in_use {
                return;
            }
            let dst_off = dst_mix.buffer_offset;
            let dst_cnt = dst_mix.buffer_count;
            for i in 0..mix.buffer_count {
                for j in 0..dst_cnt {
                    let mv = mix
                        .mix_volumes
                        .get(i)
                        .and_then(|r| r.get(j))
                        .copied()
                        .unwrap_or(0.0);
                    let vol = mix.volume * mv;
                    if vol != 0.0 {
                        self.mix_slot_const(
                            mix.buffer_offset.saturating_add(i),
                            dst_off.saturating_add(j),
                            vol,
                        );
                    }
                }
            }
        } else if mix.dst_splitter_id != UNUSED_SPLITTER_ID
            && mix.buffer_count > 0
            && let Ok(sp_idx) = usize::try_from(mix.dst_splitter_id)
        {
            let dest_list = self
                .splitters
                .get(sp_idx)
                .map_or_else(Vec::new, |sp| sp.destinations.clone());
            for (dest_idx, &did) in dest_list.iter().enumerate() {
                let Some(dest) = self.splitter_dests.get(did) else {
                    continue;
                };
                if !dest.in_use {
                    continue;
                }
                let Ok(dst_mix_idx) = usize::try_from(dest.mix_id) else {
                    continue;
                };
                let Some(dst_mix) = self.mixes.get(dst_mix_idx) else {
                    continue;
                };
                if !dst_mix.in_use {
                    continue;
                }
                let wrapped_ch = dest_idx.checked_rem(mix.buffer_count).unwrap_or(0);
                let src_slot = mix.buffer_offset.saturating_add(wrapped_ch);
                let dst_off = dst_mix.buffer_offset;
                let dst_cnt = dst_mix.buffer_count;
                let dest_vols = dest.mix_volumes;
                for j in 0..dst_cnt {
                    let vol = mix.volume * dest_vols.get(j).copied().unwrap_or(0.0);
                    if vol != 0.0 {
                        self.mix_slot_const(src_slot, dst_off.saturating_add(j), vol);
                    }
                }
            }
        }
    }

    fn scale_mix_volume(&mut self, mix: &MixInfo) {
        if (mix.volume - 1.0).abs() < f32::EPSILON {
            return;
        }
        for i in 0..mix.buffer_count {
            let slot = mix.buffer_offset.saturating_add(i);
            let start = slot.saturating_mul(self.sample_count);
            let end = start.saturating_add(self.sample_count);
            if let Some(buf) = self.mix_buffers.get_mut(start..end) {
                apply_volume_ramp_in_place(buf, mix.volume, mix.volume);
            }
        }
    }

    #[expect(clippy::too_many_lines, reason = "one arm per sink type")]
    fn process_sinks(
        &mut self,
        device_volumes: [f32; 3],
        master_volume: f32,
        hle_mem: &mut dyn GuestMemoryAccess,
        pcm_sink: &Arc<dyn AudioPcmSink>,
    ) {
        let final_offset = self.mixes.first().map_or(0, |m| m.buffer_offset);
        let sink_count = self.sinks.len();

        for sidx in 0..sink_count {
            let Some(sink) = self.sinks.get(sidx).cloned() else {
                continue;
            };
            if !sink.in_use || sink.input_count == 0 {
                continue;
            }
            match sink.kind {
                SinkKind::Device => {
                    let dev_vol = device_volume_for_name(&sink.device_name, device_volumes);
                    let eff_vol = (dev_vol * master_volume).max(0.0);
                    let out_ch = if sink.downmix_enabled && sink.input_count == 6 {
                        self.interleaved_out.clear();
                        self.interleaved_out
                            .resize(self.sample_count.saturating_mul(2), 0);
                        let c = sink.downmix_coeff;
                        let slot_at = |ch_idx: usize| -> usize {
                            let raw = sink.inputs.get(ch_idx).copied().unwrap_or(0);
                            final_offset.saturating_add(usize::try_from(raw.max(0)).unwrap_or(0))
                        };
                        let bases = [
                            slot_at(0).saturating_mul(self.sample_count),
                            slot_at(1).saturating_mul(self.sample_count),
                            slot_at(2).saturating_mul(self.sample_count),
                            slot_at(3).saturating_mul(self.sample_count),
                            slot_at(4).saturating_mul(self.sample_count),
                            slot_at(5).saturating_mul(self.sample_count),
                        ];
                        let coeffs = [
                            f64::from(c[0]),
                            f64::from(c[1]),
                            f64::from(c[2]),
                            f64::from(c[3]),
                        ];
                        for i in 0..self.sample_count {
                            let ch_sample = |idx: usize| -> f64 {
                                let base = bases.get(idx).copied().unwrap_or(0);
                                f64::from(
                                    self.mix_buffers
                                        .get(base.saturating_add(i))
                                        .copied()
                                        .unwrap_or(0),
                                )
                            };
                            let left = ch_sample(0) * coeffs[0]
                                + ch_sample(2) * coeffs[1]
                                + ch_sample(3) * coeffs[2]
                                + ch_sample(4) * coeffs[3];
                            let right = ch_sample(1) * coeffs[0]
                                + ch_sample(2) * coeffs[1]
                                + ch_sample(3) * coeffs[2]
                                + ch_sample(5) * coeffs[3];
                            let l = clamp_f64_to_i16(left);
                            let r = clamp_f64_to_i16(right);
                            let base = i.saturating_mul(2);
                            if let Some(dst) = self.interleaved_out.get_mut(base) {
                                *dst = l;
                            }
                            if let Some(dst) = self.interleaved_out.get_mut(base.saturating_add(1))
                            {
                                *dst = r;
                            }
                        }
                        2_u32
                    } else {
                        let ch_n = sink.input_count.min(MAX_CHANNELS);
                        self.interleaved_out.clear();
                        self.interleaved_out
                            .resize(self.sample_count.saturating_mul(ch_n), 0);
                        for ch in 0..ch_n {
                            let raw = sink.inputs.get(ch).copied().unwrap_or(0);
                            let slot = final_offset
                                .saturating_add(usize::try_from(raw.max(0)).unwrap_or(0));
                            let src_base = slot.saturating_mul(self.sample_count);
                            for i in 0..self.sample_count {
                                let sample = self
                                    .mix_buffers
                                    .get(src_base.saturating_add(i))
                                    .copied()
                                    .unwrap_or(0);
                                let clamped = i16::try_from(
                                    sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX)),
                                )
                                .unwrap_or(0);
                                let dst_idx = i.saturating_mul(ch_n).saturating_add(ch);
                                if let Some(dst) = self.interleaved_out.get_mut(dst_idx) {
                                    *dst = clamped;
                                }
                            }
                        }
                        u32::try_from(ch_n).unwrap_or(2)
                    };

                    self.diag.device_sink_calls = self.diag.device_sink_calls.saturating_add(1);
                    pcm_sink.submit_pcm_i16(
                        self.stream_id,
                        self.sample_rate,
                        out_ch,
                        eff_vol,
                        &self.interleaved_out,
                    );
                }
                SinkKind::CircularBuffer => {
                    if sink.circ_address != 0 && sink.circ_size > 0 {
                        let mut pos = sink.circ_current_pos;
                        let byte_len = self.sample_count.saturating_mul(2);
                        self.scratch_bytes.resize(byte_len, 0);
                        for ch in 0..sink.input_count.min(MAX_CHANNELS) {
                            let raw = sink.inputs.get(ch).copied().unwrap_or(0);
                            let slot = final_offset
                                .saturating_add(usize::try_from(raw.max(0)).unwrap_or(0));
                            let src_base = slot.saturating_mul(self.sample_count);
                            for i in 0..self.sample_count {
                                let sample = self
                                    .mix_buffers
                                    .get(src_base.saturating_add(i))
                                    .copied()
                                    .unwrap_or(0);
                                let s16 = i16::try_from(
                                    sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX)),
                                )
                                .unwrap_or(0);
                                let off = i.saturating_mul(2);
                                if let Some(dst) =
                                    self.scratch_bytes.get_mut(off..off.saturating_add(2))
                                {
                                    dst.copy_from_slice(&s16.to_le_bytes());
                                }
                            }
                            let _ = hle_mem.write_bytes(
                                GuestVAddr::new(sink.circ_address.saturating_add(u64::from(pos))),
                                WriterId::HleService(0),
                                &self.scratch_bytes,
                            );
                            pos = pos.saturating_add(u32::try_from(byte_len).unwrap_or(0));
                            if pos >= sink.circ_size {
                                pos = 0;
                            }
                        }
                        if let Some(s_mut) = self.sinks.get_mut(sidx) {
                            let prev = s_mut.circ_current_pos;
                            s_mut.circ_last_pos2 = s_mut.circ_last_pos;
                            s_mut.circ_last_pos = prev;
                            let step = u32::try_from(s_mut.input_count)
                                .unwrap_or(0)
                                .saturating_mul(s_mut.circ_sample_count)
                                .saturating_mul(2);
                            s_mut.circ_current_pos = s_mut
                                .circ_current_pos
                                .saturating_add(step)
                                .checked_rem(s_mut.circ_size)
                                .unwrap_or(0);
                        }
                    }
                }
                SinkKind::Invalid => {}
            }
        }
    }

    fn mix_ramp_slot(&mut self, src_slot: usize, dst_slot: usize, prev_vol: f32, cur_vol: f32) {
        if prev_vol == 0.0 && cur_vol == 0.0 {
            return;
        }
        let n = self.sample_count;
        let src_base = src_slot.saturating_mul(n);
        let dst_base = dst_slot.saturating_mul(n);
        if src_base.saturating_add(n) > self.mix_buffers.len()
            || dst_base.saturating_add(n) > self.mix_buffers.len()
        {
            return;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "sample_count is <= 1024 and exact in f32"
        )]
        let ramp = (cur_vol - prev_vol) / (n as f32);
        let mut gain = prev_vol;
        for i in 0..n {
            let s = self
                .mix_buffers
                .get(src_base.saturating_add(i))
                .copied()
                .unwrap_or(0);
            let scaled = scale_i32_by_f32(s, gain);
            if let Some(dst) = self.mix_buffers.get_mut(dst_base.saturating_add(i)) {
                *dst = dst.saturating_add(scaled);
            }
            gain += ramp;
        }
    }

    fn mix_slot_const(&mut self, src_slot: usize, dst_slot: usize, vol: f32) {
        self.mix_ramp_slot(src_slot, dst_slot, vol, vol);
    }

    fn copy_mix_slot(&mut self, src_slot: usize, dst_slot: usize) {
        if src_slot == dst_slot {
            return;
        }
        let n = self.sample_count;
        let src_base = src_slot.saturating_mul(n);
        let dst_base = dst_slot.saturating_mul(n);
        if src_base.saturating_add(n) > self.mix_buffers.len()
            || dst_base.saturating_add(n) > self.mix_buffers.len()
        {
            return;
        }
        for i in 0..n {
            let v = self
                .mix_buffers
                .get(src_base.saturating_add(i))
                .copied()
                .unwrap_or(0);
            if let Some(dst) = self.mix_buffers.get_mut(dst_base.saturating_add(i)) {
                *dst = v;
            }
        }
    }
}

fn end_wave_buffer(st: &mut VoiceState, stream_ended: bool) {
    if let Some(slot) = st.wave_buffer_valid.get_mut(st.wave_buffer_index) {
        *slot = false;
    }
    st.loop_count = 0;
    if stream_ended {
        st.played_sample_count = 0;
    }
    st.wave_buffer_index = st.wave_buffer_index.saturating_add(1) % MAX_WAVE_BUFFERS;
    st.wave_buffers_consumed = st.wave_buffers_consumed.saturating_add(1);
}

#[expect(
    clippy::too_many_arguments,
    reason = "wavebuffer PCM16 decoder mirrors Vibeden DecodePcm<s16>"
)]
fn decode_pcm_i16(
    hle_mem: &mut dyn GuestMemoryAccess,
    scratch: &mut Vec<u8>,
    out: &mut [i16],
    buffer: u64,
    buffer_size: u64,
    start_offset: u32,
    end_offset: u32,
    offset: u32,
    channel_count: usize,
    target_channel: usize,
    samples_to_read: usize,
) -> usize {
    if buffer == 0 || buffer_size == 0 || start_offset >= end_offset || channel_count == 0 {
        return 0;
    }
    let avail = usize::try_from(
        end_offset
            .saturating_sub(start_offset)
            .saturating_sub(offset),
    )
    .unwrap_or(0);
    let count = samples_to_read.min(avail).min(out.len());
    if count == 0 {
        return 0;
    }
    let frame_index = u64::from(start_offset).saturating_add(u64::from(offset));
    let ch_u64 = u64::try_from(channel_count).unwrap_or(1);
    let byte_off = frame_index.saturating_mul(ch_u64).saturating_mul(2);
    let byte_len = count.saturating_mul(channel_count).saturating_mul(2);
    if byte_off >= buffer_size {
        return 0;
    }
    let readable = usize::try_from(buffer_size.saturating_sub(byte_off)).unwrap_or(0);
    let clamped_count = readable
        .checked_div(channel_count.saturating_mul(2))
        .unwrap_or(0)
        .min(count);
    let read_bytes = clamped_count
        .saturating_mul(channel_count)
        .saturating_mul(2)
        .min(byte_len);
    if clamped_count == 0 {
        return 0;
    }
    scratch.resize(read_bytes, 0);
    if hle_mem
        .read_bytes(GuestVAddr::new(buffer.saturating_add(byte_off)), scratch)
        .is_err()
    {
        return 0;
    }
    let stride = channel_count.saturating_mul(2);
    let ch_byte = target_channel.saturating_mul(2);
    for i in 0..clamped_count {
        let off = i.saturating_mul(stride).saturating_add(ch_byte);
        if let Some(dst) = out.get_mut(i) {
            *dst = read_i16_le(scratch, off).unwrap_or(0);
        }
    }
    clamped_count
}

#[expect(
    clippy::too_many_arguments,
    reason = "wavebuffer PCMFloat decoder mirrors Vibeden DecodePcm<f32>"
)]
fn decode_pcm_f32(
    hle_mem: &mut dyn GuestMemoryAccess,
    scratch: &mut Vec<u8>,
    out: &mut [i16],
    buffer: u64,
    buffer_size: u64,
    start_offset: u32,
    end_offset: u32,
    offset: u32,
    channel_count: usize,
    target_channel: usize,
    samples_to_read: usize,
) -> usize {
    if buffer == 0 || buffer_size == 0 || start_offset >= end_offset || channel_count == 0 {
        return 0;
    }
    let avail = usize::try_from(
        end_offset
            .saturating_sub(start_offset)
            .saturating_sub(offset),
    )
    .unwrap_or(0);
    let count = samples_to_read.min(avail).min(out.len());
    if count == 0 {
        return 0;
    }
    let frame_index = u64::from(start_offset).saturating_add(u64::from(offset));
    let ch_u64 = u64::try_from(channel_count).unwrap_or(1);
    let byte_off = frame_index.saturating_mul(ch_u64).saturating_mul(4);
    if byte_off >= buffer_size {
        return 0;
    }
    let readable = usize::try_from(buffer_size.saturating_sub(byte_off)).unwrap_or(0);
    let clamped_count = readable
        .checked_div(channel_count.saturating_mul(4))
        .unwrap_or(0)
        .min(count);
    let read_bytes = clamped_count
        .saturating_mul(channel_count)
        .saturating_mul(4);
    if clamped_count == 0 {
        return 0;
    }
    scratch.resize(read_bytes, 0);
    if hle_mem
        .read_bytes(GuestVAddr::new(buffer.saturating_add(byte_off)), scratch)
        .is_err()
    {
        return 0;
    }
    let stride = channel_count.saturating_mul(4);
    let ch_byte = target_channel.saturating_mul(4);
    for i in 0..clamped_count {
        let off = i.saturating_mul(stride).saturating_add(ch_byte);
        let f = sanitize_finite(read_f32_le(scratch, off).unwrap_or(0.0));
        if let Some(dst) = out.get_mut(i) {
            *dst = clamp_f32_to_i16(f * 32_767.0);
        }
    }
    clamped_count
}

#[expect(clippy::too_many_arguments, reason = "wavebuffer PCM8 decoder")]
fn decode_pcm_i8(
    hle_mem: &mut dyn GuestMemoryAccess,
    scratch: &mut Vec<u8>,
    out: &mut [i16],
    buffer: u64,
    buffer_size: u64,
    start_offset: u32,
    end_offset: u32,
    offset: u32,
    channel_count: usize,
    target_channel: usize,
    samples_to_read: usize,
) -> usize {
    if buffer == 0 || buffer_size == 0 || start_offset >= end_offset || channel_count == 0 {
        return 0;
    }
    let avail = usize::try_from(
        end_offset
            .saturating_sub(start_offset)
            .saturating_sub(offset),
    )
    .unwrap_or(0);
    let count = samples_to_read.min(avail).min(out.len());
    if count == 0 {
        return 0;
    }
    let frame_index = u64::from(start_offset).saturating_add(u64::from(offset));
    let ch_u64 = u64::try_from(channel_count).unwrap_or(1);
    let byte_off = frame_index.saturating_mul(ch_u64);
    if byte_off >= buffer_size {
        return 0;
    }
    let readable = usize::try_from(buffer_size.saturating_sub(byte_off)).unwrap_or(0);
    let clamped_count = readable.checked_div(channel_count).unwrap_or(0).min(count);
    let read_bytes = clamped_count.saturating_mul(channel_count);
    if clamped_count == 0 {
        return 0;
    }
    scratch.resize(read_bytes, 0);
    if hle_mem
        .read_bytes(GuestVAddr::new(buffer.saturating_add(byte_off)), scratch)
        .is_err()
    {
        return 0;
    }
    for i in 0..clamped_count {
        let off = i
            .saturating_mul(channel_count)
            .saturating_add(target_channel);
        let b = scratch.get(off).copied().unwrap_or(0);
        let s8 = i8::from_le_bytes([b]);
        if let Some(dst) = out.get_mut(i) {
            *dst = i16::from(s8).saturating_mul(256);
        }
    }
    clamped_count
}

#[expect(
    clippy::too_many_arguments,
    reason = "Nintendo GC-ADPCM decoder mirrors Vibeden DecodeAdpcm bit-for-bit"
)]
fn decode_adpcm(
    hle_mem: &mut dyn GuestMemoryAccess,
    scratch: &mut Vec<u8>,
    out: &mut [i16],
    buffer: u64,
    buffer_size: u64,
    start_offset: u32,
    end_offset: u32,
    offset: u32,
    samples_to_read: usize,
    coefficients: &[i16; 16],
    ctx: &mut AdpcmContext,
) -> usize {
    const SAMPLES_PER_FRAME: u64 = 14;
    const NIBBLES_PER_FRAME: u64 = 16;

    if buffer == 0 || buffer_size == 0 || end_offset <= start_offset {
        return 0;
    }
    let start_pos = u64::from(start_offset).saturating_add(u64::from(offset));
    if start_pos >= u64::from(end_offset) {
        return 0;
    }
    let avail = usize::try_from(u64::from(end_offset).saturating_sub(start_pos)).unwrap_or(0);
    let to_process = samples_to_read.min(avail).min(out.len());
    if to_process == 0 {
        return 0;
    }

    let rem_in_frame = start_pos % SAMPLES_PER_FRAME;
    let mut pos_nibble = (start_pos / SAMPLES_PER_FRAME)
        .saturating_mul(NIBBLES_PER_FRAME)
        .saturating_add(rem_in_frame);
    if rem_in_frame != 0 {
        pos_nibble = pos_nibble.saturating_add(2);
    }
    let last_sample =
        start_pos.saturating_add(u64::try_from(to_process).unwrap_or(1).saturating_sub(1));
    let last_nibble = (last_sample / SAMPLES_PER_FRAME)
        .saturating_mul(NIBBLES_PER_FRAME)
        .saturating_add(2)
        .saturating_add(last_sample % SAMPLES_PER_FRAME);

    let byte_start = pos_nibble / 2;
    let byte_end = (last_nibble / 2).saturating_add(1).min(buffer_size);
    if byte_end <= byte_start {
        return 0;
    }
    let read_len = usize::try_from(byte_end.saturating_sub(byte_start)).unwrap_or(0);
    if read_len == 0 {
        return 0;
    }
    scratch.resize(read_len, 0);
    if hle_mem
        .read_bytes(GuestVAddr::new(buffer.saturating_add(byte_start)), scratch)
        .is_err()
    {
        return 0;
    }

    let mut header = ctx.header;
    let mut scale = u32::from(header & 0xF);
    let mut coeff_idx = usize::from((header >> 4) & 0x7);
    let mut coeff0 = i64::from(
        coefficients
            .get(coeff_idx.saturating_mul(2))
            .copied()
            .unwrap_or(0),
    );
    let mut coeff1 = i64::from(
        coefficients
            .get(coeff_idx.saturating_mul(2).saturating_add(1))
            .copied()
            .unwrap_or(0),
    );
    let mut yn0 = ctx.yn0;
    let mut yn1 = ctx.yn1;

    let mut read_index = 0_usize;
    let mut write_index = 0_usize;
    let mut remaining = to_process;

    while remaining > 0 && write_index < out.len() {
        if pos_nibble.is_multiple_of(NIBBLES_PER_FRAME) {
            let Some(&hdr_byte) = scratch.get(read_index) else {
                break;
            };
            read_index = read_index.saturating_add(1);
            header = u16::from(hdr_byte);
            scale = u32::from(header & 0xF);
            coeff_idx = usize::from((header >> 4) & 0x7);
            coeff0 = i64::from(
                coefficients
                    .get(coeff_idx.saturating_mul(2))
                    .copied()
                    .unwrap_or(0),
            );
            coeff1 = i64::from(
                coefficients
                    .get(coeff_idx.saturating_mul(2).saturating_add(1))
                    .copied()
                    .unwrap_or(0),
            );
            pos_nibble = pos_nibble.saturating_add(2);
        }

        let Some(&byte) = scratch.get(read_index) else {
            break;
        };
        let nibble = if (pos_nibble & 1) != 0 {
            read_index = read_index.saturating_add(1);
            u32::from(byte & 0xF)
        } else {
            u32::from(byte >> 4)
        };
        // Two's complement 4-bit nibble: 0..7 -> 0..7, 8..15 -> -8..-1.
        let step = i64::from((i32::try_from(nibble).unwrap_or(0) ^ 8).wrapping_sub(8));
        let xn = step.wrapping_shl(scale);
        let prediction = coeff0
            .saturating_mul(i64::from(yn0))
            .saturating_add(coeff1.saturating_mul(i64::from(yn1)));
        let sample = xn
            .wrapping_shl(11)
            .saturating_add(0x400)
            .saturating_add(prediction)
            >> 11;
        let clamped = i16::try_from(sample.clamp(-0x8000, 0x7FFF)).unwrap_or(0);
        yn1 = yn0;
        yn0 = clamped;
        if let Some(dst) = out.get_mut(write_index) {
            *dst = clamped;
        }
        write_index = write_index.saturating_add(1);
        pos_nibble = pos_nibble.saturating_add(1);
        remaining = remaining.saturating_sub(1);
    }

    ctx.header = header;
    ctx.yn0 = yn0;
    ctx.yn1 = yn1;
    write_index
}

fn resample_q15(
    output: &mut [i32],
    input: &[i16],
    ratio_q15: i64,
    fraction_q15: &mut i64,
    quality: SrcQuality,
) {
    // Fast exact 1:1 path (48 kHz voices at pitch = 1.0).
    if ratio_q15 == FRAC_ONE && *fraction_q15 == 0 {
        for (i, dst) in output.iter_mut().enumerate() {
            // Center tap matches 4-tap filter alignment (`input[i + 1]`).
            *dst = i32::from(input.get(i.saturating_add(1)).copied().unwrap_or(0));
        }
        return;
    }

    let mut read_idx = 0_usize;
    let mut frac = *fraction_q15;

    match quality {
        SrcQuality::Low => {
            for dst in output.iter_mut() {
                let pick = read_idx.saturating_add(usize::from(frac >= (FRAC_ONE / 2)));
                *dst = i32::from(input.get(pick).copied().unwrap_or(0));
                frac = frac.saturating_add(ratio_q15);
                let step = usize::try_from((frac >> FRAC_BITS).max(0)).unwrap_or(0);
                read_idx = read_idx.saturating_add(step);
                frac &= FRAC_MASK;
            }
        }
        SrcQuality::Medium | SrcQuality::High => {
            for dst in output.iter_mut() {
                let y0 = f32::from(input.get(read_idx).copied().unwrap_or(0));
                let y1 = f32::from(input.get(read_idx.saturating_add(1)).copied().unwrap_or(0));
                let y2 = f32::from(input.get(read_idx.saturating_add(2)).copied().unwrap_or(0));
                let y3 = f32::from(input.get(read_idx.saturating_add(3)).copied().unwrap_or(0));
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "frac is masked to 0..32767 and exact in f32"
                )]
                let t = (frac as f32) * (1.0 / 32_768.0);
                // 4-point Catmull-Rom cubic interpolation (C1 continuous, exact at integer taps).
                let c0 = y1;
                let c1 = 0.5 * (y2 - y0);
                let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
                let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
                let val = ((c3 * t + c2) * t + c1) * t + c0;
                *dst = clamp_f32_to_i32(val);
                frac = frac.saturating_add(ratio_q15);
                let step = usize::try_from((frac >> FRAC_BITS).max(0)).unwrap_or(0);
                read_idx = read_idx.saturating_add(step);
                frac &= FRAC_MASK;
            }
        }
    }

    *fraction_q15 = frac;
}

fn apply_biquad_in_place(buf: &mut [i32], bq: BiquadParam, st: &mut BiquadState) {
    let mut s0 = st.s0;
    let mut s1 = st.s1;
    let mut s2 = st.s2;
    let mut s3 = st.s3;
    for sample_slot in buf.iter_mut() {
        let x = f64::from(*sample_slot);
        let y = x * bq.b[0] + s0 * bq.b[1] + s1 * bq.b[2] + s2 * bq.a[0] + s3 * bq.a[1];
        let y_clamped = if y.is_finite() {
            y.clamp(f64::from(i32::MIN), f64::from(i32::MAX))
        } else {
            0.0
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "y_clamped is finite and clamped to i32::MIN..=i32::MAX"
        )]
        let out_i32 = y_clamped as i32;
        *sample_slot = out_i32;
        s1 = s0;
        s0 = x;
        s3 = s2;
        s2 = y_clamped;
    }
    st.s0 = s0;
    st.s1 = s1;
    st.s2 = s2;
    st.s3 = s3;
}

fn apply_volume_ramp_in_place(buf: &mut [i32], prev_vol: f32, cur_vol: f32) {
    if prev_vol == 0.0 && cur_vol == 0.0 {
        buf.fill(0);
        return;
    }
    if (prev_vol - 1.0).abs() < f32::EPSILON && (cur_vol - 1.0).abs() < f32::EPSILON {
        return;
    }
    if buf.is_empty() {
        return;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "buf.len() is <= 1024 and exact in f32"
    )]
    let ramp = (cur_vol - prev_vol) / (buf.len() as f32);
    let mut gain = prev_vol;
    for slot in buf.iter_mut() {
        *slot = scale_i32_by_f32(*slot, gain);
        gain += ramp;
    }
}

fn reset_aux_dsp_info(hle_mem: &mut dyn GuestMemoryAccess, info_addr: u64) {
    if info_addr == 0 {
        return;
    }
    let zeros = [0_u8; 16];
    let _ = hle_mem.write_bytes(GuestVAddr::new(info_addr), WriterId::HleService(0), &zeros);
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors Vibeden WriteAuxBufferDsp circular buffer layout"
)]
fn write_aux_buffer_dsp(
    hle_mem: &mut dyn GuestMemoryAccess,
    scratch: &mut Vec<u8>,
    send_info_addr: u64,
    send_buf_addr: u64,
    count_max: u32,
    input: &[i32],
    write_offset: u32,
    update_count: u32,
) {
    let write_count = u32::try_from(input.len()).unwrap_or(0);
    if count_max == 0 || write_count == 0 || write_count > count_max {
        return;
    }
    let mut info_bytes = [0_u8; 0x40];
    if hle_mem
        .read_bytes(GuestVAddr::new(send_info_addr), &mut info_bytes)
        .is_err()
    {
        return;
    }
    let base_write_off = read_u32_le(&info_bytes, 0x04).unwrap_or(0);
    let mut target = base_write_off.saturating_add(write_offset);
    if target > count_max {
        return;
    }
    let mut rem = write_count;
    let mut pos = 0_usize;
    while rem > 0 {
        let to_write = count_max.saturating_sub(target).min(rem);
        let n = usize::try_from(to_write).unwrap_or(0);
        if n > 0 {
            scratch.clear();
            scratch.reserve(n.saturating_mul(4));
            for i in 0..n {
                let s = input.get(pos.saturating_add(i)).copied().unwrap_or(0);
                scratch.extend_from_slice(&s.to_le_bytes());
            }
            let addr = send_buf_addr.saturating_add(u64::from(target).saturating_mul(4));
            let _ = hle_mem.write_bytes(GuestVAddr::new(addr), WriterId::HleService(0), scratch);
        }
        target = target
            .saturating_add(to_write)
            .checked_rem(count_max)
            .unwrap_or(0);
        rem = rem.saturating_sub(to_write);
        pos = pos.saturating_add(n);
    }
    if update_count != 0 {
        let new_off = base_write_off
            .saturating_add(update_count)
            .checked_rem(count_max)
            .unwrap_or(0);
        write_u32_le(&mut info_bytes, 0x04, new_off);
        let _ = hle_mem.write_bytes(
            GuestVAddr::new(send_info_addr),
            WriterId::HleService(0),
            &info_bytes,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors Vibeden ReadAuxBufferDsp circular buffer layout"
)]
fn read_aux_buffer_dsp(
    hle_mem: &mut dyn GuestMemoryAccess,
    scratch: &mut Vec<u8>,
    ret_info_addr: u64,
    ret_buf_addr: u64,
    count_max: u32,
    output: &mut [i32],
    read_offset: u32,
    update_count: u32,
) -> usize {
    let read_count = u32::try_from(output.len()).unwrap_or(0);
    if count_max == 0 || read_count == 0 || read_count > count_max {
        return 0;
    }
    let mut info_bytes = [0_u8; 0x40];
    if hle_mem
        .read_bytes(GuestVAddr::new(ret_info_addr), &mut info_bytes)
        .is_err()
    {
        return 0;
    }
    let base_read_off = read_u32_le(&info_bytes, 0x00).unwrap_or(0);
    let mut target = base_read_off.saturating_add(read_offset);
    if target > count_max {
        return 0;
    }
    let mut rem = read_count;
    let mut pos = 0_usize;
    while rem > 0 {
        let to_read = count_max.saturating_sub(target).min(rem);
        let n = usize::try_from(to_read).unwrap_or(0);
        if n > 0 {
            scratch.resize(n.saturating_mul(4), 0);
            let addr = ret_buf_addr.saturating_add(u64::from(target).saturating_mul(4));
            if hle_mem.read_bytes(GuestVAddr::new(addr), scratch).is_err() {
                return pos;
            }
            for i in 0..n {
                let s = read_i32_le(scratch, i.saturating_mul(4)).unwrap_or(0);
                if let Some(dst) = output.get_mut(pos.saturating_add(i)) {
                    *dst = s;
                }
            }
        }
        target = target
            .saturating_add(to_read)
            .checked_rem(count_max)
            .unwrap_or(0);
        rem = rem.saturating_sub(to_read);
        pos = pos.saturating_add(n);
    }
    if update_count != 0 {
        let new_off = base_read_off
            .saturating_add(update_count)
            .checked_rem(count_max)
            .unwrap_or(0);
        write_u32_le(&mut info_bytes, 0x00, new_off);
        let _ = hle_mem.write_bytes(
            GuestVAddr::new(ret_info_addr),
            WriterId::HleService(0),
            &info_bytes,
        );
    }
    pos
}

fn slice_peak_i32(buf: &[i32]) -> u32 {
    let mut peak = 0_u32;
    for &s in buf {
        peak = peak.max(s.unsigned_abs());
    }
    peak
}

fn device_volume_for_name(name: &str, device_volumes: [f32; 3]) -> f32 {
    // Matches `AUDIO_DEVICE_NAMES` order in `audio.rs`:
    // 0 = AudioStereoJackOutput, 1 = AudioBuiltInSpeakerOutput, 2 = AudioTvOutput.
    let idx = match name {
        "AudioStereoJackOutput" => 0,
        "AudioBuiltInSpeakerOutput" => 1,
        // Unknown names play as the TV output.
        _ => 2,
    };
    sanitize_finite(device_volumes.get(idx).copied().unwrap_or(1.0)).max(0.0)
}

fn sanitize_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn scale_i32_by_f32(sample: i32, gain: f32) -> i32 {
    let scaled = f64::from(sample) * f64::from(sanitize_finite(gain));
    let clamped = if scaled.is_finite() {
        scaled.clamp(f64::from(i32::MIN), f64::from(i32::MAX))
    } else {
        0.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to finite i32::MIN..=i32::MAX"
    )]
    let out = clamped as i32;
    out
}

fn clamp_f32_to_i32(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to finite -2147483520.0..=2147483520.0 within i32 bounds"
    )]
    let out = v.clamp(-2_147_483_520.0, 2_147_483_520.0) as i32;
    out
}

fn clamp_f64_to_i16(v: f64) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to finite -32768.0..=32767.0 within i16 bounds"
    )]
    let out = v.clamp(-32_768.0, 32_767.0) as i16;
    out
}

fn clamp_f32_to_i16(v: f32) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to finite -32768.0..=32767.0 within i16 bounds"
    )]
    let out = v.clamp(-32_768.0, 32_767.0) as i16;
    out
}

fn slice_bounded(buf: &[u8], start: usize, len: usize) -> &[u8] {
    let end = start.saturating_add(len).min(buf.len());
    buf.get(start..end).unwrap_or(&[])
}

fn decode_cstr_256(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(buf.get(..end).unwrap_or(&[])).into_owned()
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes(slice.try_into().ok()?))
}

fn read_i16_le(bytes: &[u8], offset: usize) -> Option<i16> {
    read_u16_le(bytes, offset).map(|v| i16::from_le_bytes(v.to_le_bytes()))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    read_u32_le(bytes, offset).map(|v| i32::from_le_bytes(v.to_le_bytes()))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    read_u32_le(bytes, offset).map(f32::from_bits)
}

fn write_u8(buf: &mut [u8], offset: usize, val: u8) {
    if let Some(slot) = buf.get_mut(offset) {
        *slot = val;
    }
}

fn write_u32_le(buf: &mut [u8], offset: usize, val: u32) {
    if let Some(dst) = buf.get_mut(offset..offset.saturating_add(4)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_u64_le(buf: &mut [u8], offset: usize, val: u64) {
    if let Some(dst) = buf.get_mut(offset..offset.saturating_add(8)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "unit tests construct synthetic audren UpdateData buffers with fixed offsets"
)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use viberden_memory_model::{GuestAccessError, GuestMemoryAccess, KernelZeroKind};
    use viberden_types::{ByteLen, GuestVAddr, WriterId};

    use super::*;
    use crate::services::audio::{AudioPcmSink, AudioRendererParams};

    #[derive(Default)]
    struct TestGuestMem {
        pages: BTreeMap<u64, u8>,
    }

    impl TestGuestMem {
        fn write_raw(&mut self, addr: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.pages.insert(addr + i as u64, b);
            }
        }
    }

    impl GuestMemoryAccess for TestGuestMem {
        fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            let base = addr.get();
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = self.pages.get(&(base + i as u64)).copied().unwrap_or(0);
            }
            Ok(())
        }

        fn write_bytes(
            &mut self,
            addr: GuestVAddr,
            _writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            self.write_raw(addr.get(), src);
            Ok(())
        }

        fn zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            _writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            let zeros = vec![0u8; len.get() as usize];
            self.write_raw(addr.get(), &zeros);
            Ok(())
        }

        fn kernel_zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            _kind: KernelZeroKind,
        ) -> Result<(), GuestAccessError> {
            self.zero_range(addr, len, writer)
        }
    }

    #[expect(
        clippy::type_complexity,
        reason = "records the raw arguments of each submit"
    )]
    #[derive(Debug, Default)]
    struct CaptureSink {
        frames: Mutex<Vec<(u32, u32, u32, f32, Vec<i16>)>>,
    }

    impl AudioPcmSink for CaptureSink {
        fn submit_pcm_metadata(&self, _: u32, _: u32, _: f32, _: u64) {}

        fn submit_pcm_i16(
            &self,
            stream_id: u32,
            sample_rate: u32,
            channel_count: u32,
            volume: f32,
            samples: &[i16],
        ) {
            self.frames.lock().unwrap().push((
                stream_id,
                sample_rate,
                channel_count,
                volume,
                samples.to_vec(),
            ));
        }
    }

    fn base_params(voices: u32, sub_mixes: u32, effects: u32, sinks: u32) -> AudioRendererParams {
        AudioRendererParams {
            sample_rate: 48_000,
            sample_count: 16,
            mixes: 8,
            sub_mixes,
            voices,
            sinks,
            effects,
            perf_frames: 0,
            voice_drop_enabled: 0,
            rendering_device: 0,
            execution_mode: 0,
            splitter_infos: 0,
            splitter_destinations: 0,
            external_context_size: 0,
            revision: u32::from_le_bytes(*b"REV8"),
        }
    }

    #[test]
    fn pcm16_voice_through_submix_and_device_sink_renders_and_advances_status() {
        let mut core = AudioRendererCore::new(base_params(1, 1, 0, 1), 7);
        let mut mem = TestGuestMem::default();
        let sink = Arc::new(CaptureSink::default());
        let sink_dyn: Arc<dyn AudioPcmSink> = Arc::clone(&sink) as Arc<dyn AudioPcmSink>;

        // Place 32 mono PCM16 samples (= 2 frames of 16 samples) at 0x1000_0000.
        let wave_va = 0x1000_0000_u64;
        let mut wave_bytes = Vec::new();
        for _ in 0..32 {
            wave_bytes.extend_from_slice(&10_000_i16.to_le_bytes());
        }
        mem.write_raw(wave_va, &wave_bytes);

        let build_update = |is_new: bool, sent_to_dsp: bool| -> Vec<u8> {
            let rev = u32::from_le_bytes(*b"REV8");
            let beh_sz = 0x10_usize;
            let vres_sz = VOICE_RESOURCE_IN_SIZE;
            let voice_sz = VOICE_IN_V1_SIZE;
            let mix_sz = MIX_DIRTY_HEADER_SIZE + 2 * MIX_IN_SIZE;
            let sink_sz = SINK_IN_SIZE;
            let total =
                AUDIO_UPDATE_DATA_HEADER_SIZE + beh_sz + vres_sz + voice_sz + mix_sz + sink_sz;
            let mut buf = vec![0u8; total];
            write_u32_le(&mut buf, 0x00, rev);
            write_u32_le(&mut buf, 0x04, beh_sz as u32);
            write_u32_le(&mut buf, 0x0C, voice_sz as u32);
            write_u32_le(&mut buf, 0x10, vres_sz as u32);
            write_u32_le(&mut buf, 0x18, mix_sz as u32);
            write_u32_le(&mut buf, 0x1C, sink_sz as u32);
            write_u32_le(&mut buf, 0x3C, total as u32);

            let mut cur = AUDIO_UPDATE_DATA_HEADER_SIZE;
            write_u32_le(&mut buf, cur, rev);
            cur += beh_sz;

            // VoiceChannelResource[0]: route to submix buffer 0 (L) and 1 (R) at 1.0 and 0.5.
            write_u32_le(&mut buf, cur + 0x04, 1.0_f32.to_bits());
            write_u32_le(&mut buf, cur + 0x08, 0.5_f32.to_bits());
            buf[cur + 0x64] = 1; // in_use
            cur += vres_sz;

            // Voice[0]: mono 48kHz PCM16, pitch=1.0, vol=0.5, routed to SubMix 1.
            write_u32_le(&mut buf, cur, 0);
            buf[cur + 0x008] = u8::from(is_new);
            buf[cur + 0x009] = 1; // in_use
            buf[cur + 0x00A] = 0; // Started
            buf[cur + 0x00B] = 2; // PcmInt16
            write_u32_le(&mut buf, cur + 0x00C, 48_000);
            write_u32_le(&mut buf, cur + 0x018, 1); // mono
            write_u32_le(&mut buf, cur + 0x01C, 1.0_f32.to_bits());
            write_u32_le(&mut buf, cur + 0x020, 0.5_f32.to_bits());
            write_u32_le(&mut buf, cur + 0x03C, 1); // wave_buffer_count
            write_u32_le(&mut buf, cur + 0x058, 1); // mix_id = SubMix 1
            write_u32_le(&mut buf, cur + 0x05C, UNUSED_SPLITTER_ID.cast_unsigned());
            // WaveBuffer[0] at 0x060
            let wb = cur + 0x060;
            write_u64_le(&mut buf, wb, wave_va);
            write_u64_le(&mut buf, wb + 0x08, wave_bytes.len() as u64);
            write_u32_le(&mut buf, wb + 0x10, 0);
            write_u32_le(&mut buf, wb + 0x14, 32);
            buf[wb + 0x1A] = u8::from(sent_to_dsp);
            write_u32_le(&mut buf, cur + 0x140, 0); // channel_resource_ids[0] = 0
            cur += voice_sz;

            // Mixes (dirty mode REV8): FinalMix 0 + SubMix 1 -> FinalMix 0 (identity 2ch).
            write_u32_le(&mut buf, cur + 0x04, 2); // dirty count = 2
            let m0 = cur + MIX_DIRTY_HEADER_SIZE;
            write_u32_le(&mut buf, m0, 1.0_f32.to_bits());
            write_u32_le(&mut buf, m0 + 0x004, 48_000);
            write_u32_le(&mut buf, m0 + 0x008, 2);
            buf[m0 + 0x00C] = 1; // in_use
            write_u32_le(&mut buf, m0 + 0x010, 0); // mix_id = FinalMix 0
            write_u32_le(&mut buf, m0 + 0x924, UNUSED_MIX_ID.cast_unsigned());
            write_u32_le(&mut buf, m0 + 0x928, UNUSED_SPLITTER_ID.cast_unsigned());

            let m1 = m0 + MIX_IN_SIZE;
            write_u32_le(&mut buf, m1, 1.0_f32.to_bits());
            write_u32_le(&mut buf, m1 + 0x004, 48_000);
            write_u32_le(&mut buf, m1 + 0x008, 2);
            buf[m1 + 0x00C] = 1; // in_use
            write_u32_le(&mut buf, m1 + 0x010, 1); // mix_id = SubMix 1
            // mix_volumes[0][0] = 1.0, mix_volumes[1][1] = 1.0
            write_u32_le(&mut buf, m1 + 0x024, 1.0_f32.to_bits());
            write_u32_le(
                &mut buf,
                m1 + 0x024 + (MAX_MIX_BUFFERS + 1) * 4,
                1.0_f32.to_bits(),
            );
            write_u32_le(&mut buf, m1 + 0x924, 0); // dest_mix_id = FinalMix 0
            write_u32_le(&mut buf, m1 + 0x928, UNUSED_SPLITTER_ID.cast_unsigned());
            cur += mix_sz;

            // Sink[0]: DeviceSink stereo (inputs 0, 1).
            buf[cur] = 1; // DeviceSink
            buf[cur + 1] = 1; // in_use
            let name = b"AudioStereoJackOutput\0";
            buf[cur + 0x020..cur + 0x020 + name.len()].copy_from_slice(name);
            write_u32_le(&mut buf, cur + 0x120, 2);
            buf[cur + 0x124] = 0;
            buf[cur + 0x125] = 1;
            buf
        };

        // Frame 0: is_new=true -> VoiceOutStatus reports 0, render produces 16 stereo frames.
        let out0 = core.update_and_render(
            &build_update(true, false),
            0x400,
            true,
            [1.0; 3],
            1.0,
            &mut mem,
            &sink_dyn,
        );
        assert_eq!(
            read_u64_le(&out0, AUDIO_UPDATE_DATA_HEADER_SIZE).unwrap(),
            0
        );

        // Frame 1: VoiceOutStatus reports 16 played samples, 0 consumed wavebuffers.
        let out1 = core.update_and_render(
            &build_update(false, true),
            0x400,
            true,
            [1.0; 3],
            1.0,
            &mut mem,
            &sink_dyn,
        );
        assert_eq!(
            read_u64_le(&out1, AUDIO_UPDATE_DATA_HEADER_SIZE).unwrap(),
            16
        );
        assert_eq!(
            read_u32_le(&out1, AUDIO_UPDATE_DATA_HEADER_SIZE + 8).unwrap(),
            0
        );

        // Frame 2: WaveBuffer finished during Frame 1 -> consumed == 1, played == 32.
        let out2 = core.update_and_render(
            &build_update(false, true),
            0x400,
            true,
            [1.0; 3],
            1.0,
            &mut mem,
            &sink_dyn,
        );
        assert_eq!(
            read_u64_le(&out2, AUDIO_UPDATE_DATA_HEADER_SIZE).unwrap(),
            32
        );
        assert_eq!(
            read_u32_le(&out2, AUDIO_UPDATE_DATA_HEADER_SIZE + 8).unwrap(),
            1
        );

        let frames = sink.frames.lock().unwrap();
        assert_eq!(frames.len(), 3);
        let (sid, sr, ch, vol, ref pcm1) = frames[1];
        assert_eq!((sid, sr, ch), (7, 48_000, 2));
        assert!((vol - 1.0).abs() < 1e-6);
        // 10_000 * voice_vol(0.5) * mix_vol(L=1.0, R=0.5) => L=5000, R=2500.
        assert_eq!(pcm1[0], 5_000);
        assert_eq!(pcm1[1], 2_500);
    }

    #[test]
    fn adpcm_decoder_matches_gc_adpcm_prediction_exact() {
        let mut mem = TestGuestMem::default();
        // Frame: header = 0x04 (coeff_idx=0, scale=4 => step*16), nibbles: 0x12 => (+1, +2).
        // With coeff0 = 2048 (1.0 in Q11), coeff1 = 0, yn0 = 0, yn1 = 0:
        // sample 0: ((1*16)<<11 + 0x400 + 0) >> 11 = 16
        // sample 1: ((2*16)<<11 + 0x400 + 2048*16) >> 11 = 32 + 16 = 48
        let frame = [0x04_u8, 0x12, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        mem.write_raw(0x2000_0000, &frame);
        let mut coeffs = [0_i16; 16];
        coeffs[0] = 2048;
        let mut ctx = AdpcmContext::default();
        let mut scratch = Vec::new();
        let mut out = [0_i16; 14];
        let n = decode_adpcm(
            &mut mem,
            &mut scratch,
            &mut out,
            0x2000_0000,
            frame.len() as u64,
            0,
            14,
            0,
            14,
            &coeffs,
            &mut ctx,
        );
        assert_eq!(n, 14);
        assert_eq!(out[0], 16);
        assert_eq!(out[1], 48);
        assert_eq!(out[2], 48);
    }

    #[test]
    fn aux_effect_return_buffer_feeds_device_sink_with_6ch_downmix() {
        let mut core = AudioRendererCore::new(base_params(0, 0, 1, 1), 9);
        let mut mem = TestGuestMem::default();
        let sink = Arc::new(CaptureSink::default());
        let sink_dyn: Arc<dyn AudioPcmSink> = Arc::clone(&sink) as Arc<dyn AudioPcmSink>;

        let send_base = 0x3000_0000_u64;
        let ret_base = 0x3001_0000_u64;
        // AuxBufferInfo (0x80 bytes) followed by 6 channels x 16 i32 samples in return_buffer.
        // Put FL=4000, FR=2000, C=1000, LFE=0, BL=0, BR=0.
        let mut ret_samples = Vec::new();
        for ch_val in [4000_i32, 2000, 1000, 0, 0, 0] {
            for _ in 0..16 {
                ret_samples.extend_from_slice(&ch_val.to_le_bytes());
            }
        }
        mem.write_raw(ret_base + AUX_BUFFER_INFO_SIZE, &ret_samples);

        let rev = u32::from_le_bytes(*b"REV9");
        let beh_sz = 0x10_usize;
        let eff_sz = EFFECT_IN_SIZE;
        let mix_sz = MIX_DIRTY_HEADER_SIZE + MIX_IN_SIZE;
        let sink_sz = SINK_IN_SIZE;
        let total = AUDIO_UPDATE_DATA_HEADER_SIZE + beh_sz + eff_sz + mix_sz + sink_sz;
        let mut buf = vec![0u8; total];
        write_u32_le(&mut buf, 0x00, rev);
        write_u32_le(&mut buf, 0x04, beh_sz as u32);
        write_u32_le(&mut buf, 0x14, eff_sz as u32);
        write_u32_le(&mut buf, 0x18, mix_sz as u32);
        write_u32_le(&mut buf, 0x1C, sink_sz as u32);
        write_u32_le(&mut buf, 0x3C, total as u32);

        let mut cur = AUDIO_UPDATE_DATA_HEADER_SIZE;
        write_u32_le(&mut buf, cur, rev);
        cur += beh_sz;

        // Effect[0]: Aux on FinalMix (mix_id=0), process_order=0, 6 channels.
        buf[cur] = 2; // Aux
        buf[cur + 1] = 1; // is_new
        buf[cur + 2] = 1; // enabled
        write_u32_le(&mut buf, cur + 4, 0); // mix_id = 0
        write_u32_le(&mut buf, cur + 0x18, 0); // process_order = 0
        let spec = cur + 0x20;
        for c in 0..6 {
            buf[spec + c] = c as u8;
            buf[spec + 0x18 + c] = c as u8;
        }
        write_u32_le(&mut buf, spec + 0x30, 6); // mix_buffer_count
        write_u32_le(&mut buf, spec + 0x38, 192); // count_max
        write_u64_le(&mut buf, spec + 0x40, send_base);
        write_u64_le(&mut buf, spec + 0x50, ret_base);
        cur += eff_sz;

        // Mixes (dirty mode): FinalMix 0 with 6 buffers.
        write_u32_le(&mut buf, cur + 0x04, 1);
        let m0 = cur + MIX_DIRTY_HEADER_SIZE;
        write_u32_le(&mut buf, m0, 1.0_f32.to_bits());
        write_u32_le(&mut buf, m0 + 0x004, 48_000);
        write_u32_le(&mut buf, m0 + 0x008, 6);
        buf[m0 + 0x00C] = 1;
        write_u32_le(&mut buf, m0 + 0x010, 0);
        write_u32_le(&mut buf, m0 + 0x924, UNUSED_MIX_ID.cast_unsigned());
        write_u32_le(&mut buf, m0 + 0x928, UNUSED_SPLITTER_ID.cast_unsigned());
        cur += mix_sz;

        // Sink[0]: DeviceSink 6ch with 6->2 downmix enabled (coeffs: 1.0, 0.5, 0.0, 0.5).
        buf[cur] = 1;
        buf[cur + 1] = 1;
        write_u32_le(&mut buf, cur + 0x120, 6);
        for c in 0..6 {
            buf[cur + 0x124 + c] = c as u8;
        }
        buf[cur + 0x12B] = 1; // downmix_enabled
        write_u32_le(&mut buf, cur + 0x12C, 1.0_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x130, 0.5_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x134, 0.0_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x138, 0.5_f32.to_bits());

        let _ = core.update_and_render(&buf, 0x400, true, [1.0; 3], 1.0, &mut mem, &sink_dyn);
        let frames = sink.frames.lock().unwrap();
        assert_eq!(frames.len(), 1);
        let (_, _, ch, _, ref pcm) = frames[0];
        assert_eq!(ch, 2);
        // L = 4000*1.0 + 1000*0.5 = 4500, R = 2000*1.0 + 1000*0.5 = 2500.
        assert_eq!(pcm[0], 4500);
        assert_eq!(pcm[1], 2500);
    }

    #[test]
    fn rev_lt_8_looping_wavebuffer_ignores_zero_loop_count_and_maps_tv_device_volume() {
        let mut core = AudioRendererCore::new(base_params(1, 0, 0, 1), 11);
        let mut mem = TestGuestMem::default();
        let sink = Arc::new(CaptureSink::default());
        let sink_dyn: Arc<dyn AudioPcmSink> = Arc::clone(&sink) as Arc<dyn AudioPcmSink>;

        // 16-sample looping PCM16 buffer (equal to one frame so it wraps every frame).
        let pcm_va = 0x4000_0000_u64;
        let mut pcm_bytes = Vec::with_capacity(32);
        for _ in 0..16 {
            pcm_bytes.extend_from_slice(&4000_i16.to_le_bytes());
        }
        mem.write_raw(pcm_va, &pcm_bytes);

        let rev = u32::from_le_bytes(*b"REV4");
        let beh_sz = 0x10_usize;
        let vres_sz = VOICE_RESOURCE_IN_SIZE;
        let voice_sz = VOICE_IN_V1_SIZE;
        let mix_sz = MIX_IN_SIZE;
        let sink_sz = SINK_IN_SIZE;
        let total = AUDIO_UPDATE_DATA_HEADER_SIZE + beh_sz + vres_sz + voice_sz + mix_sz + sink_sz;
        let mut buf = vec![0u8; total];
        write_u32_le(&mut buf, 0x00, rev);
        write_u32_le(&mut buf, 0x04, beh_sz as u32);
        write_u32_le(&mut buf, 0x0C, voice_sz as u32);
        write_u32_le(&mut buf, 0x10, vres_sz as u32);
        write_u32_le(&mut buf, 0x18, mix_sz as u32);
        write_u32_le(&mut buf, 0x1C, sink_sz as u32);
        write_u32_le(&mut buf, 0x3C, total as u32);

        let mut cur = AUDIO_UPDATE_DATA_HEADER_SIZE;
        write_u32_le(&mut buf, cur, rev);
        cur += beh_sz;

        // VoiceChannelResource[0]: unity gain to mix buffer 0 & 1.
        buf[cur + 0x64] = 1;
        write_u32_le(&mut buf, cur + 0x04, 1.0_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x08, 1.0_f32.to_bits());
        cur += vres_sz;

        // Voice[0]: REV4 PCM16 mono looping with guest loop_count=0 (must loop forever on REV<8).
        let voice_off = cur;
        buf[cur + 0x008] = 1; // is_new
        buf[cur + 0x009] = 1; // in_use
        buf[cur + 0x00A] = 0; // Started
        buf[cur + 0x00B] = 2; // PcmInt16
        write_u32_le(&mut buf, cur + 0x00C, 48_000);
        write_u32_le(&mut buf, cur + 0x018, 1); // mono
        write_u32_le(&mut buf, cur + 0x01C, 1.0_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x020, 1.0_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x03C, 1); // wave_buffer_count
        write_u32_le(&mut buf, cur + 0x058, 0); // FinalMix
        write_u32_le(&mut buf, cur + 0x05C, UNUSED_SPLITTER_ID.cast_unsigned());
        let wb0 = cur + 0x060;
        write_u64_le(&mut buf, wb0, pcm_va);
        write_u64_le(&mut buf, wb0 + 0x08, pcm_bytes.len() as u64);
        write_u32_le(&mut buf, wb0 + 0x10, 0);
        write_u32_le(&mut buf, wb0 + 0x14, 16);
        buf[wb0 + 0x18] = 1; // loop_enabled = true
        buf[wb0 + 0x1A] = 0; // sent_to_dsp = false
        write_u32_le(&mut buf, wb0 + 0x1C, 0); // loop_count = 0 (ignored in REV<8)
        cur += voice_sz;

        // FinalMix[0] (non-dirty layout for REV4).
        write_u32_le(&mut buf, cur, 1.0_f32.to_bits());
        write_u32_le(&mut buf, cur + 0x004, 48_000);
        write_u32_le(&mut buf, cur + 0x008, 2);
        buf[cur + 0x00C] = 1;
        write_u32_le(&mut buf, cur + 0x924, UNUSED_MIX_ID.cast_unsigned());
        write_u32_le(&mut buf, cur + 0x928, UNUSED_SPLITTER_ID.cast_unsigned());
        cur += mix_sz;

        // DeviceSink[0] named "AudioTvOutput" (index 2 in AUDIO_DEVICE_NAMES).
        buf[cur] = 1;
        buf[cur + 1] = 1;
        let tv_name = b"AudioTvOutput";
        buf[cur + 0x020..cur + 0x020 + tv_name.len()].copy_from_slice(tv_name);
        write_u32_le(&mut buf, cur + 0x120, 2);
        buf[cur + 0x124] = 0;
        buf[cur + 0x125] = 1;

        // Set StereoJack=0.0, BuiltInSpeaker=0.0, TvOutput=0.5 -> must pick index 2 (0.5).
        let dev_vols = [0.0_f32, 0.0, 0.5];
        let _ = core.update_and_render(&buf, 0x400, true, dev_vols, 1.0, &mut mem, &sink_dyn);

        // Subsequent frames keep sent_to_dsp=1 and is_new=0; looping voice must keep emitting!
        buf[voice_off + 0x008] = 0;
        buf[wb0 + 0x1A] = 1;
        let _ = core.update_and_render(&buf, 0x400, true, dev_vols, 1.0, &mut mem, &sink_dyn);
        let _ = core.update_and_render(&buf, 0x400, true, dev_vols, 1.0, &mut mem, &sink_dyn);

        let frames = sink.frames.lock().unwrap();
        assert_eq!(frames.len(), 3);
        assert!((frames[2].3 - 0.5).abs() < 1e-6);
        // Frame 3 must still carry non-zero looped samples (not terminated after loop 1).
        assert!(frames[2].4.iter().all(|&s| s == 4000));
        assert_eq!(
            device_volume_for_name("AudioStereoJackOutput", [0.25, 0.5, 0.75]),
            0.25
        );
        assert_eq!(
            device_volume_for_name("AudioBuiltInSpeakerOutput", [0.25, 0.5, 0.75]),
            0.5
        );
        assert_eq!(
            device_volume_for_name("AudioTvOutput", [0.25, 0.5, 0.75]),
            0.75
        );
    }
}
