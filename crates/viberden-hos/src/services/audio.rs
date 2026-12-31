//! Horizon OS pure Layer 1 audio services (`#![forbid(unsafe_code)]`).
//!
//! Direct Rust translation of the isolated Horizon OS audio service interfaces from
//! `Vibeden/src/core/hle/service/audio/`:
//! - `audout:u` ([`AudioOutManager`] + [`AudioOut`]) with bounded 32-buffer queue, deterministic
//!   buffer release, and optional [`AudioPcmSink`] hook for future Layer 2 WASAPI output.
//! - `audren:u` ([`AudioRendererManager`] + [`AudioRenderer`] + [`AudioDevice`]) with checked
//!   `GetWorkBufferSize`, `REV*` revision validation, and valid 64-byte `UpdateDataHeader` replies.
//! - `audctl` ([`AudioControllerService`]) with target volume, mute, output mode, and active target.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex};

use viberden_types::{GuestVAddr, KernelObjectHandle};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, MAX_BUFFER_COPY_BYTES_PER_DESC,
    MAX_BUFFER_COPY_BYTES_TOTAL, OutObject, PendingAudrenUpdate, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;
use crate::services::audio_renderer::AudioRendererCore;
use crate::svc::KernelState;

const AUDIO_ERROR_MODULE: u32 = 153;

const fn audio_result(desc: u32) -> ResultCode {
    ResultCode::from_raw(AUDIO_ERROR_MODULE.wrapping_add(desc.wrapping_shl(9)))
}

/// Audio service result: resource not found (`module = 153, desc = 1`).
pub const AUDIO_RESULT_NOT_FOUND: ResultCode = audio_result(1);
/// Audio service result: operation failed (`module = 153, desc = 2`).
pub const AUDIO_RESULT_OPERATION_FAILED: ResultCode = audio_result(2);
/// Audio service result: invalid sample rate (`module = 153, desc = 3`).
pub const AUDIO_RESULT_INVALID_SAMPLE_RATE: ResultCode = audio_result(3);
/// Audio service result: insufficient buffer (`module = 153, desc = 4`).
pub const AUDIO_RESULT_INSUFFICIENT_BUFFER: ResultCode = audio_result(4);
/// Audio service result: out of sessions (`module = 153, desc = 5`).
pub const AUDIO_RESULT_OUT_OF_SESSIONS: ResultCode = audio_result(5);
/// Audio service result: buffer count limit reached (`module = 153, desc = 8`).
pub const AUDIO_RESULT_BUFFER_COUNT_REACHED: ResultCode = audio_result(8);
/// Audio service result: invalid channel count (`module = 153, desc = 10`).
pub const AUDIO_RESULT_INVALID_CHANNEL_COUNT: ResultCode = audio_result(10);
/// Audio service result: invalid update info (`module = 153, desc = 41`).
pub const AUDIO_RESULT_INVALID_UPDATE_INFO: ResultCode = audio_result(41);
/// Audio service result: operation not supported (`module = 153, desc = 513`).
pub const AUDIO_RESULT_NOT_SUPPORTED: ResultCode = audio_result(513);
/// Audio service result: invalid argument (`module = 153, desc = 900`).
pub const AUDIO_RESULT_INVALID_ARGUMENT: ResultCode = audio_result(900);
/// Audio service result: invalid handle (`module = 153, desc = 1536`).
pub const AUDIO_RESULT_INVALID_HANDLE: ResultCode = audio_result(1536);
/// Audio service result: invalid revision (`module = 153, desc = 1537`).
pub const AUDIO_RESULT_INVALID_REVISION: ResultCode = audio_result(1537);

/// Fixed byte length of a Horizon OS `AudioDeviceName` entry (`0x100`).
pub const AUDIO_DEVICE_NAME_SIZE: usize = 0x100;
/// Maximum simultaneously queued/released buffers per `IAudioOut` session (`32`).
pub const AUDIO_OUT_MAX_BUFFERS: usize = 32;
/// Maximum simultaneous `IAudioOut` sessions (`4`).
pub const AUDIO_OUT_MAX_SESSIONS: usize = 4;
/// Maximum simultaneous `IAudioRenderer` sessions (`2`).
pub const AUDIO_RENDERER_MAX_SESSIONS: usize = 2;
/// Default `audout:u` sample rate (`48000 Hz`).
pub const AUDIO_OUT_DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Samples per channel of one audio frame of the console (5 ms).
const AUDIO_FRAME_SAMPLES: u64 = 240;
/// Default `audout:u` channel count (`2`, stereo).
pub const AUDIO_OUT_DEFAULT_CHANNELS: u32 = 2;
/// Horizon OS `SampleFormat::PcmInt16` (`2`).
pub const AUDIO_SAMPLE_FORMAT_PCM_INT16: u32 = 2;
/// Horizon OS `AudioOutState::Started` (`0`).
pub const AUDIO_OUT_STATE_STARTED: u32 = 0;
/// Horizon OS `AudioOutState::Stopped` (`1`).
pub const AUDIO_OUT_STATE_STOPPED: u32 = 1;
/// Size of `AudioOutBuffer` descriptor in bytes (`0x28`).
pub const AUDIO_OUT_BUFFER_STRUCT_SIZE: usize = 0x28;
/// Size of `AudioRendererParameterInternal` in bytes (`0x34`).
pub const AUDIO_RENDERER_PARAM_SIZE: usize = 0x34;
/// Size of `UpdateDataHeader` in bytes (`0x40`).
pub const AUDIO_UPDATE_DATA_HEADER_SIZE: usize = 0x40;
/// Minimum `audctl` target volume (`0`).
pub const AUDIO_CTL_VOLUME_MIN: i32 = 0;
/// Maximum `audctl` target volume (`15`).
pub const AUDIO_CTL_VOLUME_MAX: i32 = 15;
/// Number of `audctl` output targets (`0..6`: None, Hdmi, Speaker, Headphone, Type3, Type4).
pub const AUDIO_CTL_TARGET_COUNT: usize = 6;

const DEFAULT_DEVICE_OUT_NAME: &str = "DeviceOut";
const DEFAULT_DEVICE_IN_NAME: &str = "DeviceIn";
/// Maximum simultaneously queued/released buffers per `IAudioIn` session (`32`).
pub const AUDIO_IN_MAX_BUFFERS: usize = 32;
/// Maximum simultaneous `IAudioIn` sessions (`4`).
pub const AUDIO_IN_MAX_SESSIONS: usize = 4;
/// Default `audin:u` sample rate (`48000 Hz`).
pub const AUDIO_IN_DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Default `audin:u` channel count (`2`, stereo).
pub const AUDIO_IN_DEFAULT_CHANNELS: u32 = 2;
/// Horizon OS `AudioInState::Started` (`0`).
pub const AUDIO_IN_STATE_STARTED: u32 = 0;
/// Horizon OS `AudioInState::Stopped` (`1`).
pub const AUDIO_IN_STATE_STOPPED: u32 = 1;
/// Maximum simultaneous `AcquireAudioOutputDeviceNotification` handles per `IAudioDevice` (`64`).
pub const MAX_AUDIO_DEVICE_NOTIFICATIONS: usize = 64;
const AUDIO_DEVICE_NAMES: [&str; 3] = [
    "AudioStereoJackOutput",
    "AudioBuiltInSpeakerOutput",
    "AudioTvOutput",
];
const ACTIVE_AUDIO_DEVICE_NAME: &str = "AudioTvOutput";
const REV_MAGIC: u32 = u32::from_le_bytes(*b"REV\0");
const NATIVE_REV_MAGIC: u32 = u32::from_le_bytes(*b"REv\0");
const REV1_MAGIC: u32 = u32::from_le_bytes(*b"REV1");
const MAX_USER_REVISION: u32 = 15;
const MAX_NATIVE_REVISION: u32 = 16;

/// Static command table for `audout:u::IAudioOutManager`.
pub const AUDOUT_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "ListAudioOuts",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "OpenAudioOut",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ListAudioOutsAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "OpenAudioOutAuto",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audout:u::IAudioOut`.
pub const AUDOUT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetAudioOutState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Start",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Stop",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "AppendAudioOutBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "RegisterBufferEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetReleasedAudioOutBuffers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "ContainsAudioOutBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "AppendAudioOutBufferAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "GetReleasedAudioOutBuffersAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetAudioOutBufferCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetAudioOutPlayedSampleCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "FlushAudioOutBuffers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "SetAudioOutVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetAudioOutVolume",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audren:u::IAudioRendererManager`.
pub const AUDREN_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenAudioRenderer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetWorkBufferSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetAudioDeviceService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "OpenAudioRendererForManualExecution",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetAudioDeviceServiceWithRevisionInfo",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audren:u::IAudioRenderer`.
pub const AUDREN_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetSampleRate",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetSampleCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetMixBufferCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "RequestUpdate",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "Start",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "Stop",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "QuerySystemEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "SetRenderingTimeLimit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetRenderingTimeLimit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "RequestUpdateAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "ExecuteAudioRendererRendering",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "SetVoiceDropParameter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetVoiceDropParameter",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audren:u::IAudioDevice`.
pub const AUDIO_DEVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "ListAudioDeviceName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetAudioDeviceOutputVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetAudioDeviceOutputVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetActiveAudioDeviceName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "QueryAudioDeviceSystemEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetActiveChannelCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "ListAudioDeviceNameAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "SetAudioDeviceOutputVolumeAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "GetAudioDeviceOutputVolumeAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetActiveAudioDeviceNameAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "QueryAudioDeviceInputEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "QueryAudioDeviceOutputEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetActiveAudioOutputDeviceName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "ListAudioOutputDeviceName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "AcquireAudioOutputDeviceNotification",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "ReleaseAudioOutputDeviceNotification",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 19,
        name: "SetAudioDeviceOutputVolumeAutoTuneEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "IsAudioDeviceOutputVolumeAutoTuneEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audctl::IAudioController`.
pub const AUDCTL_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetTargetVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetTargetVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetTargetVolumeMin",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetTargetVolumeMax",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "IsTargetMute",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "SetTargetMute",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetAudioOutputMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "SetAudioOutputMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetForceMutePolicy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetOutputModeSetting",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "SetOutputModeSetting",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "SetHeadphoneOutputLevelMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "GetHeadphoneOutputLevelMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "NotifyHeadphoneVolumeWarningDisplayedEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 30,
        name: "SetSpeakerAutoMuteEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "IsSpeakerAutoMuteEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 32,
        name: "GetActiveOutputTarget",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 34,
        name: "AcquireTargetNotification",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audin:u::IAudioInManager`.
pub const AUDIN_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "ListAudioIns",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "OpenAudioIn",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ListAudioInsAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "OpenAudioInAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "ListAudioInsAutoFiltered",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "OpenAudioInProtocolSpecified",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audin:u::IAudioIn`.
pub const AUDIN_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetAudioInState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Start",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Stop",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "AppendAudioInBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "RegisterBufferEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetReleasedAudioInBuffers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "ContainsAudioInBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "AppendUacInBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "AppendAudioInBufferAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetReleasedAudioInBuffersAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "AppendUacInBufferAuto",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetAudioInBufferCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "SetDeviceGain",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetDeviceGain",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "FlushAudioInBuffers",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Optional Layer 2 PCM output sink hook (e.g. `viberden-audio-host` WASAPI backend).
pub trait AudioPcmSink: Send + Sync + fmt::Debug {
    /// Called when `IAudioOut` accepts a PCM buffer for playback.
    fn submit_pcm_metadata(
        &self,
        sample_rate: u32,
        channel_count: u32,
        volume: f32,
        sample_count: u64,
    );

    /// Submits interleaved signed 16-bit PCM samples for `stream_id` to the host mixer.
    ///
    /// Default no-op preserves existing metadata-only test sinks.
    fn submit_pcm_i16(
        &self,
        _stream_id: u32,
        _sample_rate: u32,
        _channel_count: u32,
        _volume: f32,
        _samples: &[i16],
    ) {
    }

    /// Drops any queued host PCM samples for `stream_id` (called on stream stop/flush/close).
    fn clear_stream(&self, _stream_id: u32) {}

    /// Reports cumulative `audren:u` DSP stage diagnostics for session telemetry.
    fn report_audren_diag(&self, _stream_id: u32, _diag: super::audio_renderer::AudrenDiagStats) {}

    /// Returns `true` when this sink paces PCM buffer release in real time (e.g. a real Layer 2
    /// WASAPI backend), or `false` when `IAudioOut` releases buffers immediately without real-time
    /// PCM consumption pacing (the default for headless/observing sinks).
    fn paces_buffer_release(&self) -> bool {
        false
    }

    /// Drains and returns the number of previously submitted buffers that a paced sink
    /// (`paces_buffer_release() == true`) has finished consuming and is ready to release back
    /// to the guest. Ignored when `paces_buffer_release() == false`.
    fn take_released_buffer_count(&self) -> usize {
        0
    }
}

/// Hard per-buffer guest PCM read cap (`2 MiB`, > 10 s of 48 kHz stereo PCM16).
const MAX_AUDIO_OUT_PCM_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct AudioTimer {
    event: KernelObjectHandle,
    due_tick: u64,
    /// `0` for a one-shot timer.
    period_ticks: u64,
}

/// Audio events scheduled on the guest clock.
///
/// Without a real output device the guest clock is what consumes PCM: releasing buffers as soon
/// as they are queued lets a mixing thread loop without ever blocking and starve its core.
#[derive(Debug, Default, viberden_state::SaveState)]
struct AudioTimeline {
    timers: Vec<AudioTimer>,
}

impl AudioTimeline {
    fn schedule(&mut self, event: KernelObjectHandle, due_tick: u64, period_ticks: u64) {
        self.cancel(event);
        self.timers.push(AudioTimer {
            event,
            due_tick,
            period_ticks,
        });
    }

    /// Fires `event` every `period_ticks` from now on; one that already does keeps its pace.
    fn repeat(&mut self, event: KernelObjectHandle, now_tick: u64, period_ticks: u64) {
        let repeats = |t: &AudioTimer| t.event == event && t.period_ticks == period_ticks;
        if !self.timers.iter().any(repeats) {
            self.schedule(event, now_tick.saturating_add(period_ticks), period_ticks);
        }
    }

    fn cancel(&mut self, event: KernelObjectHandle) {
        self.timers.retain(|t| t.event != event);
    }
}

/// Converts `samples` at `sample_rate` into guest clock ticks, never `0`.
fn samples_to_ticks(samples: u64, sample_rate: u32, cntfrq_hz: u32) -> u64 {
    samples
        .saturating_mul(u64::from(cntfrq_hz))
        .checked_div(u64::from(sample_rate))
        .unwrap_or(0)
        .max(1)
}

/// Shared per-session state for `audout:u`, `audren:u`, and `audctl`.
#[derive(Debug, viberden_state::SaveState)]
#[state(in_place)]
pub struct AudioState {
    audout_open_sessions: usize,
    audin_open_sessions: usize,
    audren_open_sessions: usize,
    audout_instant_releases: u64,
    device_volumes: [f32; 3],
    active_channel_count: u32,
    ctl_volumes: [i32; AUDIO_CTL_TARGET_COUNT],
    ctl_muted: [bool; AUDIO_CTL_TARGET_COUNT],
    ctl_output_modes: [u32; AUDIO_CTL_TARGET_COUNT],
    ctl_output_mode_settings: [u32; AUDIO_CTL_TARGET_COUNT],
    ctl_headphone_output_level_mode: u32,
    ctl_speaker_auto_mute_enabled: bool,
    ctl_active_target: u32,
    #[state(skip, reason = "the sound device of the program")]
    pcm_sink: Option<Arc<dyn AudioPcmSink>>,
    next_stream_id: u32,
    timeline: Option<AudioTimeline>,
    nx2_sysmix_streams: BTreeMap<u32, Nx2SysmixStream>,
    nx2_sysmix_next_id: u32,
}

impl Default for AudioState {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioState {
    /// Creates a deterministic default [`AudioState`] for a new session.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            audout_open_sessions: 0,
            audin_open_sessions: 0,
            audren_open_sessions: 0,
            audout_instant_releases: 0,
            device_volumes: [1.0; 3],
            active_channel_count: AUDIO_OUT_DEFAULT_CHANNELS,
            ctl_volumes: [AUDIO_CTL_VOLUME_MAX; AUDIO_CTL_TARGET_COUNT],
            ctl_muted: [false; AUDIO_CTL_TARGET_COUNT],
            ctl_output_modes: [1; AUDIO_CTL_TARGET_COUNT],
            ctl_output_mode_settings: [3; AUDIO_CTL_TARGET_COUNT], // ch_7_1
            ctl_headphone_output_level_mode: 0,                    // Normal
            ctl_speaker_auto_mute_enabled: false,
            // Horizon OS default active output target: AudioOutputModeTarget::Speaker (2).
            ctl_active_target: 2,
            pcm_sink: None,
            next_stream_id: 1,
            timeline: None,
            nx2_sysmix_streams: BTreeMap::new(),
            nx2_sysmix_next_id: 1,
        }
    }

    /// Attaches an optional Layer 2 [`AudioPcmSink`] for PCM output observation and playback.
    pub fn set_pcm_sink(&mut self, sink: Arc<dyn AudioPcmSink>) {
        self.pcm_sink = Some(sink);
    }

    pub(crate) fn allocate_stream_id(&mut self) -> u32 {
        let id = self.next_stream_id.max(1);
        self.next_stream_id = id.wrapping_add(1).max(1);
        id
    }

    pub(crate) fn pcm_sink(&self) -> Option<Arc<dyn AudioPcmSink>> {
        self.pcm_sink.clone()
    }

    pub(crate) fn effective_master_volume(&self) -> f32 {
        let idx = usize::try_from(self.ctl_active_target).unwrap_or(2);
        let muted = self.ctl_muted.get(idx).copied().unwrap_or(false);
        if muted {
            return 0.0;
        }
        let raw = self
            .ctl_volumes
            .get(idx)
            .copied()
            .unwrap_or(AUDIO_CTL_VOLUME_MAX)
            .clamp(0, AUDIO_CTL_VOLUME_MAX);
        let vol_u8 = u8::try_from(raw).unwrap_or(15);
        f32::from(vol_u8) / 15.0
    }

    /// Returns `(buffer_va, size, open, engaged)` for a Switch 2 `audsmx:u` stream by ID.
    #[must_use]
    pub fn nx2_sysmix_stream_info(&self, stream_id: u32) -> Option<(u64, u64, bool, bool)> {
        let s = self.nx2_sysmix_streams.get(&stream_id)?;
        Some((s.buffer, s.size, s.open, s.engaged))
    }

    /// Paces `audout` and `audren` events on the guest clock.
    ///
    /// Enabled by the IPC router, which fires the scheduled events. A handler driven without a
    /// router keeps releasing buffers immediately, since nothing would ever wake its guest.
    pub fn enable_guest_clock_pacing(&mut self) {
        self.timeline.get_or_insert_default();
    }

    /// Returns the next guest tick at which an audio event fires, if any.
    #[must_use]
    pub fn next_event_tick(&self) -> Option<u64> {
        self.timeline
            .as_ref()
            .and_then(|tl| tl.timers.iter().map(|t| t.due_tick).min())
    }

    /// Returns the next guest tick for an audio event that at least one thread is currently
    /// waiting on in `WaitSynchronization`.
    #[must_use]
    pub fn next_waited_event_tick(&self, kernel: &KernelState) -> Option<u64> {
        self.timeline.as_ref().and_then(|tl| {
            tl.timers
                .iter()
                .filter(|t| kernel.event_has_waiter(t.event))
                .map(|t| t.due_tick)
                .min()
        })
    }

    /// Signals every audio event due at or before `now_tick`.
    pub fn signal_due_events(&mut self, now_tick: u64, kernel: &mut KernelState) {
        let Some(timeline) = self.timeline.as_mut() else {
            return;
        };
        timeline.timers.retain_mut(|t| {
            if t.due_tick > now_tick {
                return true;
            }
            let alive = kernel.signal_event_object(t.event).is_ok();
            // Preserve exact periodic phase across minor host wake jitter so 200 Hz audren
            // cadence does not drift low; only snap forward after a long stall (>= 8 periods).
            let next = t.due_tick.saturating_add(t.period_ticks);
            t.due_tick = if next > now_tick {
                next
            } else {
                let behind = now_tick.saturating_sub(t.due_tick);
                let missed = behind.checked_div(t.period_ticks).unwrap_or(0);
                if missed >= 8 {
                    now_tick.saturating_add(t.period_ticks)
                } else {
                    t.due_tick
                        .saturating_add(t.period_ticks.saturating_mul(missed.saturating_add(1)))
                }
            };
            alive && t.period_ticks != 0
        });
    }

    /// Returns the number of currently open `IAudioOut` sessions.
    #[must_use]
    pub const fn audout_open_sessions(&self) -> usize {
        self.audout_open_sessions
    }

    /// Returns the number of currently open `IAudioRenderer` sessions.
    #[must_use]
    pub const fn audren_open_sessions(&self) -> usize {
        self.audren_open_sessions
    }

    /// Returns the number of `IAudioOut` buffers released immediately without real-time PCM
    /// consumption pacing.
    #[must_use]
    pub const fn audout_instant_releases(&self) -> u64 {
        self.audout_instant_releases
    }
}

/// Decoded `AudioRendererParameterInternal` (52 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct AudioRendererParams {
    /// Sample rate in Hz (e.g. `48000`).
    pub sample_rate: u32,
    /// Samples per frame (e.g. `240`).
    pub sample_count: u32,
    /// Mix buffer count.
    pub mixes: u32,
    /// Sub-mix count.
    pub sub_mixes: u32,
    /// Voice count.
    pub voices: u32,
    /// Sink count.
    pub sinks: u32,
    /// Effect count.
    pub effects: u32,
    /// Performance metric frame count.
    pub perf_frames: u32,
    /// Whether voice dropping is enabled.
    pub voice_drop_enabled: u8,
    /// Rendering device selector.
    pub rendering_device: u8,
    /// Execution mode (`0` = Auto, `1` = Manual).
    pub execution_mode: u8,
    /// Splitter info count.
    pub splitter_infos: u32,
    /// Splitter destination count.
    pub splitter_destinations: i32,
    /// External context size in bytes.
    pub external_context_size: u32,
    /// User revision magic (e.g. `REV1`..`REV?` or raw `0..=15`).
    pub revision: u32,
}

impl AudioRendererParams {
    /// Parses a 52-byte `AudioRendererParameterInternal` from `raw`.
    pub fn parse(raw: &[u8]) -> Result<Self, ResultCode> {
        if raw.len() < AUDIO_RENDERER_PARAM_SIZE {
            return Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        Ok(Self {
            sample_rate: read_u32_le(raw, 0x00)?,
            sample_count: read_u32_le(raw, 0x04)?,
            mixes: read_u32_le(raw, 0x08)?,
            sub_mixes: read_u32_le(raw, 0x0C)?,
            voices: read_u32_le(raw, 0x10)?,
            sinks: read_u32_le(raw, 0x14)?,
            effects: read_u32_le(raw, 0x18)?,
            perf_frames: read_u32_le(raw, 0x1C)?,
            voice_drop_enabled: *raw.get(0x20).ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?,
            rendering_device: *raw.get(0x22).ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?,
            execution_mode: *raw.get(0x23).ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?,
            splitter_infos: read_u32_le(raw, 0x24)?,
            splitter_destinations: read_i32_le(raw, 0x28)?,
            external_context_size: read_u32_le(raw, 0x2C)?,
            revision: read_u32_le(raw, 0x30)?,
        })
    }
}

/// Decodes a Horizon OS audio revision (`REV*`, `REv*`, or raw `< 0x100`) into its numeric level.
#[must_use]
pub const fn decode_audio_revision(revision: u32) -> Option<u32> {
    if revision <= MAX_USER_REVISION {
        return Some(revision);
    }
    let magic = revision & 0x00FF_FFFF;
    let max_rev = if magic == REV_MAGIC {
        MAX_USER_REVISION
    } else if magic == NATIVE_REV_MAGIC {
        MAX_NATIVE_REVISION
    } else {
        return None;
    };
    let encoded = revision >> 24;
    if encoded < b'0' as u32 {
        return None;
    }
    let num = encoded.saturating_sub(b'0' as u32);
    if num <= max_rev { Some(num) } else { None }
}

fn align_up(val: u64, align: u64) -> Option<u64> {
    let mask = align.saturating_sub(1);
    let added = val.checked_add(mask)?;
    Some(added & !mask)
}

// Reference struct sizes from Horizon OS / Vibeden audio_core::Renderer.
const WORKBUF_MAX_EFFECTS: u64 = 256;
const WORKBUF_MAX_CHANNELS: u64 = 6;
const WORKBUF_MAX_WAVE_BUFFERS: u64 = 4;
const WORKBUF_TARGET_SAMPLE_COUNT: u64 = 240;
const WORKBUF_MIX_INFO_SIZE: u64 = 0x940;
const WORKBUF_VOICE_BUNDLE_SIZE: u64 = 0x380;
const WORKBUF_MEMORY_POOL_INFO_SIZE: u64 = 0x20;
const WORKBUF_EFFECT_RESULT_STATE_SIZE: u64 = 0x80;
const WORKBUF_UPSAMPLER_INFO_SIZE: u64 = 0x280;
const WORKBUF_EFFECT_INFO_SIZE: u64 = 0x2F0;
const WORKBUF_VOICE_STATE_SIZE: u64 = 0x100;
const WORKBUF_SINK_INFO_SIZE: u64 = 0x170;

fn calc_perf_and_cmd_buffer_bytes(
    rev: u32,
    voices: u64,
    effects: u64,
    sub_mix_total: u64,
    sinks: u64,
    perf_frames: u64,
) -> Option<u64> {
    let mut extra = 0_u64;
    if perf_frames > 0 {
        let per_frame = voices
            .checked_add(effects)?
            .checked_add(sub_mix_total)?
            .checked_add(sinks)?
            .checked_mul(0x18)?
            .checked_add(0x40)?;
        let perf_total = per_frame
            .checked_mul(perf_frames.checked_add(1)?)?
            .checked_add(0xC0)?;
        extra = extra.checked_add(align_up(perf_total, 0x100)?)?;
    }
    let cmd_buf = if rev >= 5 {
        voices
            .checked_mul(0x380)?
            .checked_add(effects.checked_mul(0x180)?)?
            .checked_add(0x8000)?
    } else {
        0x18000
    };
    extra.checked_add(cmd_buf.checked_add(0x7E)?)
}

fn calc_work_buffer_bytes(params: &AudioRendererParams, rev: u32) -> Option<u64> {
    let mixes = u64::from(params.mixes);
    let sub_mixes = u64::from(params.sub_mixes);
    let voices = u64::from(params.voices);
    let sinks = u64::from(params.sinks);
    let effects = u64::from(params.effects);
    let perf_frames = u64::from(params.perf_frames);
    let sample_count = u64::from(params.sample_count);
    let splitter_infos = u64::from(params.splitter_infos);
    let splitter_dests = u64::try_from(params.splitter_destinations).unwrap_or(0);
    let sub_mix_total = sub_mixes.checked_add(1)?;

    let mut size = align_up(mixes.checked_mul(4)?, 0x40)?;
    size = size.checked_add(sub_mixes.checked_mul(WORKBUF_MAX_EFFECTS)?.checked_mul(4)?)?;
    size = size.checked_add(sub_mix_total.checked_mul(WORKBUF_MIX_INFO_SIZE)?)?;
    size = size.checked_add(voices.checked_mul(WORKBUF_VOICE_BUNDLE_SIZE)?)?;
    size = size.checked_add(align_up(sub_mix_total.checked_mul(8)?, 0x10)?)?;
    size = size.checked_add(align_up(voices.checked_mul(8)?, 0x10)?)?;

    let sink_plus_sub = sinks.checked_add(sub_mixes)?;
    let sample_bytes = sink_plus_sub
        .checked_mul(WORKBUF_TARGET_SAMPLE_COUNT)?
        .checked_mul(4)?
        .checked_add(sample_count.checked_mul(4)?)?
        .checked_mul(mixes.checked_add(WORKBUF_MAX_CHANNELS)?)?;
    size = size.checked_add(align_up(sample_bytes, 0x40)?)?;

    if rev >= 2 {
        let node_edge = sub_mix_total
            .checked_mul(sub_mix_total)?
            .checked_add(sub_mix_total.checked_mul(8)?)?;
        size = size.checked_add(align_up(node_edge, 0x10)?)?;
        let splitter_bytes = splitter_infos
            .checked_mul(0x30)?
            .checked_add(splitter_dests.checked_mul(0xE0)?)?;
        size = size.checked_add(splitter_bytes)?;
    }

    let pool_count = voices
        .checked_mul(WORKBUF_MAX_WAVE_BUFFERS)?
        .checked_add(effects)?;
    size = size.checked_add(pool_count.checked_mul(WORKBUF_MEMORY_POOL_INFO_SIZE)?)?;

    if rev >= 9 {
        size = size.checked_add(effects.checked_mul(WORKBUF_EFFECT_RESULT_STATE_SIZE)?)?;
    }
    size = align_up(size.checked_add(0x50)?, 0x40)?;
    size = size.checked_add(sink_plus_sub.checked_mul(WORKBUF_UPSAMPLER_INFO_SIZE)?)?;
    size = size.checked_add(effects.checked_mul(WORKBUF_EFFECT_INFO_SIZE)?)?;
    size = size.checked_add(align_up(
        voices.checked_mul(WORKBUF_VOICE_STATE_SIZE)?,
        0x40,
    )?)?;
    size = size.checked_add(sinks.checked_mul(WORKBUF_SINK_INFO_SIZE)?)?;
    if rev >= 9 {
        size = size.checked_add(effects.checked_mul(WORKBUF_EFFECT_RESULT_STATE_SIZE)?)?;
    }
    let tail =
        calc_perf_and_cmd_buffer_bytes(rev, voices, effects, sub_mix_total, sinks, perf_frames)?;
    align_up(size.checked_add(tail)?, 0x1000)
}

/// Computes the Horizon OS `IAudioRendererManager::GetWorkBufferSize` work buffer size using
/// checked arithmetic (mirrors `Vibeden/src/audio_core/renderer/system.cpp`).
pub fn calc_work_buffer_size(params: &AudioRendererParams) -> Result<u64, ResultCode> {
    let rev = decode_audio_revision(params.revision).ok_or(AUDIO_RESULT_INVALID_REVISION)?;
    calc_work_buffer_bytes(params, rev).ok_or(AUDIO_RESULT_INSUFFICIENT_BUFFER)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, ResultCode> {
    let end = offset
        .checked_add(2)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, ResultCode> {
    let end = offset
        .checked_add(4)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    Ok(u32::from_le_bytes(arr))
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Result<i32, ResultCode> {
    read_u32_le(bytes, offset).map(u32::cast_signed)
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, ResultCode> {
    let end = offset
        .checked_add(8)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    Ok(u64::from_le_bytes(arr))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Result<f32, ResultCode> {
    read_u32_le(bytes, offset).map(f32::from_bits)
}

fn encode_device_name(name: &str) -> [u8; AUDIO_DEVICE_NAME_SIZE] {
    let mut out = [0u8; AUDIO_DEVICE_NAME_SIZE];
    let bytes = name.as_bytes();
    let max_copy = AUDIO_DEVICE_NAME_SIZE.saturating_sub(1);
    let len = bytes.len().min(max_copy);
    if let (Some(dst), Some(src)) = (out.get_mut(..len), bytes.get(..len)) {
        dst.copy_from_slice(src);
    }
    out
}

fn decode_cstr(buf: &[u8]) -> String {
    let bounded = buf
        .get(..buf.len().min(AUDIO_DEVICE_NAME_SIZE))
        .unwrap_or(&[]);
    let end = bounded
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(bounded.len());
    String::from_utf8_lossy(bounded.get(..end).unwrap_or(&[])).into_owned()
}

fn select_in_buffer<'a>(req: &'a IpcRequest<'a>, auto: bool) -> Option<&'a [u8]> {
    if let Some(buf) = req.buffers_a.first()
        && !buf.is_empty()
    {
        return Some(buf.as_slice());
    }
    if auto
        && let Some(buf) = req.buffers_x.first()
        && !buf.is_empty()
    {
        return Some(buf.as_slice());
    }
    None
}

#[derive(Clone, Copy)]
enum OutBufferSlot {
    B(usize, usize),
    C(usize, usize),
}

fn select_out_buffer(req: &IpcRequest<'_>, idx: usize, auto: bool) -> Option<OutBufferSlot> {
    if let Some(&cap) = req.buffer_b_lens.get(idx)
        && cap > 0
    {
        return Some(OutBufferSlot::B(idx, cap));
    }
    if auto {
        return req
            .buffer_c_lens
            .get(idx)
            .copied()
            .map(|cap| OutBufferSlot::C(idx, cap));
    }
    None
}

fn attach_out_buffer(resp: &mut IpcResponse, slot: OutBufferSlot, payload: Vec<u8>) {
    match slot {
        OutBufferSlot::B(idx, _) => resp.out_buffers_b.push((idx, payload)),
        OutBufferSlot::C(idx, _) => resp.out_buffers_c.push((idx, payload)),
    }
}

/// Horizon OS `audout:u` (`audout:u::IAudioOutManager`) service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioOutManager {
    state: Arc<Mutex<AudioState>>,
}

impl Default for AudioOutManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioOutManager {
    /// Creates an `audout:u` manager with fresh per-session [`AudioState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(AudioState::new())))
    }

    /// Creates an `audout:u` manager sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }

    fn handle_list_audio_outs(req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let Some(slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec());
        };
        let cap = match slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        if cap < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec());
        }
        let mut resp = IpcResponse::ok_raw(1_u32.to_le_bytes().to_vec());
        attach_out_buffer(
            &mut resp,
            slot,
            encode_device_name(DEFAULT_DEVICE_OUT_NAME).to_vec(),
        );
        resp
    }

    fn handle_open_audio_out(&self, req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let name = select_in_buffer(req, auto).map_or_else(String::new, decode_cstr);
        if !name.is_empty() && name != DEFAULT_DEVICE_OUT_NAME {
            return IpcResponse::err(AUDIO_RESULT_NOT_FOUND);
        }
        let Ok(raw_rate) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(raw_channels) = read_u16_le(req.raw_in, 4) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let sample_rate = if raw_rate == 0 {
            AUDIO_OUT_DEFAULT_SAMPLE_RATE
        } else if raw_rate == AUDIO_OUT_DEFAULT_SAMPLE_RATE {
            raw_rate
        } else {
            return IpcResponse::err(AUDIO_RESULT_INVALID_SAMPLE_RATE);
        };

        let channel_count = match raw_channels {
            0 => AUDIO_OUT_DEFAULT_CHANNELS,
            1 | 2 | 6 => u32::from(raw_channels),
            _ => return IpcResponse::err(AUDIO_RESULT_INVALID_CHANNEL_COUNT),
        };

        let Some(out_slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let out_cap = match out_slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        if out_cap < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }

        let stream_id = {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if guard.audout_open_sessions >= AUDIO_OUT_MAX_SESSIONS {
                return IpcResponse::err(AUDIO_RESULT_OUT_OF_SESSIONS);
            }
            guard.audout_open_sessions = guard.audout_open_sessions.saturating_add(1);
            guard.allocate_stream_id()
        };

        let mut raw_out = Vec::with_capacity(16);
        raw_out.extend_from_slice(&sample_rate.to_le_bytes());
        raw_out.extend_from_slice(&channel_count.to_le_bytes());
        raw_out.extend_from_slice(&AUDIO_SAMPLE_FORMAT_PCM_INT16.to_le_bytes());
        raw_out.extend_from_slice(&AUDIO_OUT_STATE_STOPPED.to_le_bytes());

        let audio_out = AudioOut::new(
            Arc::clone(&self.state),
            stream_id,
            sample_rate,
            channel_count,
        );
        let mut resp = IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(audio_out))],
            always_move_handles: false,
        };
        attach_out_buffer(
            &mut resp,
            out_slot,
            encode_device_name(DEFAULT_DEVICE_OUT_NAME).to_vec(),
        );
        resp
    }
}

impl ServiceHandler for AudioOutManager {
    crate::ipc::saved_service!(AudioOutManager);

    fn service_name(&self) -> &'static str {
        "audout:u"
    }

    fn interface_name(&self) -> &'static str {
        "audout:u::IAudioOutManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDOUT_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => Self::handle_list_audio_outs(req, false),
            1 => self.handle_open_audio_out(req, false),
            2 => Self::handle_list_audio_outs(req, true),
            3 => self.handle_open_audio_out(req, true),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct QueuedAudioOutBuffer {
    client_ptr: u64,
    data_addr: u64,
    data_size: u64,
    sample_count: u64,
    submitted_to_sink: bool,
    /// Guest tick at which playback ends, once started.
    due_tick: Option<u64>,
}

/// Horizon OS `audout:u::IAudioOut` sub-interface handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioOut {
    state: Arc<Mutex<AudioState>>,
    stream_id: u32,
    sample_rate: u32,
    channel_count: u32,
    started: bool,
    volume: f32,
    played_samples: u64,
    queued: VecDeque<QueuedAudioOutBuffer>,
    released: VecDeque<u64>,
    /// Guest tick at which the last scheduled buffer ends.
    playback_end_tick: u64,
    buffer_event: Option<KernelObjectHandle>,
}

impl AudioOut {
    fn new(
        state: Arc<Mutex<AudioState>>,
        stream_id: u32,
        sample_rate: u32,
        channel_count: u32,
    ) -> Self {
        Self {
            state,
            stream_id,
            sample_rate,
            channel_count,
            started: false,
            volume: 1.0,
            played_samples: 0,
            queued: VecDeque::new(),
            released: VecDeque::new(),
            playback_end_tick: 0,
            buffer_event: None,
        }
    }

    fn clear_sink_stream(&self) {
        if let Some(sink) = self.state.lock().ok().and_then(|g| g.pcm_sink()) {
            sink.clear_stream(self.stream_id);
        }
    }

    fn submit_buffer_to_sink(
        &self,
        ctx: &mut IpcContext<'_>,
        sink: &Arc<dyn AudioPcmSink>,
        buf: &QueuedAudioOutBuffer,
        master_volume: f32,
    ) {
        let effective_vol = (self.volume * master_volume).max(0.0);
        sink.submit_pcm_metadata(
            self.sample_rate,
            self.channel_count,
            effective_vol,
            buf.sample_count,
        );
        if buf.data_addr != 0 && buf.data_size >= 2 {
            let frame_bytes = u64::from(self.channel_count).saturating_mul(2).max(2);
            let aligned_bytes = buf
                .data_size
                .checked_div(frame_bytes)
                .unwrap_or(0)
                .saturating_mul(frame_bytes);
            let byte_len = usize::try_from(aligned_bytes.min(MAX_AUDIO_OUT_PCM_BYTES)).unwrap_or(0);
            if byte_len >= 2 {
                ctx.defer_audio_out_pcm(
                    GuestVAddr::new(buf.data_addr),
                    byte_len,
                    Arc::clone(sink),
                    self.stream_id,
                    self.sample_rate,
                    self.channel_count,
                    effective_vol,
                );
            }
        }
    }

    fn total_buffers(&self) -> usize {
        self.queued.len().saturating_add(self.released.len())
    }

    fn paced_by_guest_clock(&self) -> bool {
        self.state.lock().is_ok_and(|guard| {
            guard.timeline.is_some()
                && !guard
                    .pcm_sink
                    .as_ref()
                    .is_some_and(|s| s.paces_buffer_release())
        })
    }

    fn poll_paced_sink(&mut self, ctx: &mut IpcContext<'_>) {
        if !self.started || self.queued.is_empty() {
            return;
        }
        let paced = self
            .state
            .lock()
            .ok()
            .and_then(|guard| guard.pcm_sink.as_ref().map(|s| s.paces_buffer_release()))
            .unwrap_or(false);
        if paced || self.paced_by_guest_clock() {
            let _ = self.drain_queued_to_released(ctx, true);
        }
    }

    /// Schedules queued buffers back to back on the guest clock and releases the finished ones.
    fn advance_guest_clock_playback(&mut self, ctx: &mut IpcContext<'_>) -> bool {
        let now = ctx.system_tick();
        let cntfrq_hz = ctx.cntfrq_hz();
        for buf in &mut self.queued {
            if buf.due_tick.is_none() {
                let duration = samples_to_ticks(buf.sample_count, self.sample_rate, cntfrq_hz);
                // An underrun restarts playback now instead of catching up.
                self.playback_end_tick = self.playback_end_tick.max(now).saturating_add(duration);
                buf.due_tick = Some(self.playback_end_tick);
            }
        }
        let mut any = false;
        while let Some(buf) = self
            .queued
            .pop_front_if(|b| b.due_tick.is_some_and(|due| due <= now))
        {
            self.played_samples = self.played_samples.saturating_add(buf.sample_count);
            self.released.push_back(buf.client_ptr);
            any = true;
        }
        if any && let Some(event) = self.buffer_event {
            let _ = ctx.signal_event(event);
        }
        any
    }

    /// Sets when the buffer event fires next: when the buffer that plays ends, or once per audio
    /// frame while a started output has nothing left to play, as the console asks for more.
    ///
    /// Two buffers that end together are one event. A program that takes one buffer per event leaves
    /// the other behind, and would wait forever once all of them are left behind.
    fn sync_buffer_event_timer(&self, ctx: &IpcContext<'_>) {
        let Some(event) = self.buffer_event else {
            return;
        };
        let runs = self.started && self.paced_by_guest_clock();
        if let Ok(mut guard) = self.state.lock()
            && let Some(timeline) = guard.timeline.as_mut()
        {
            match self.queued.front() {
                _ if !runs => timeline.cancel(event),
                None => {
                    let frame = samples_to_ticks(
                        AUDIO_FRAME_SAMPLES,
                        AUDIO_OUT_DEFAULT_SAMPLE_RATE,
                        ctx.cntfrq_hz(),
                    );
                    timeline.repeat(event, ctx.system_tick(), frame);
                }
                Some(buf) => {
                    if let Some(due) = buf.due_tick {
                        timeline.schedule(event, due, 0);
                    }
                }
            }
        }
    }

    fn cancel_scheduled_release(&self) {
        if let Some(event) = self.buffer_event
            && let Ok(mut guard) = self.state.lock()
            && let Some(timeline) = guard.timeline.as_mut()
        {
            timeline.cancel(event);
        }
    }

    fn discard_paced_sink_releases(&self) {
        let sink = self
            .state
            .lock()
            .ok()
            .and_then(|guard| guard.pcm_sink.clone());
        if let Some(s) = sink
            && s.paces_buffer_release()
        {
            let _ = s.take_released_buffer_count();
        }
    }

    fn drain_queued_to_released(
        &mut self,
        ctx: &mut IpcContext<'_>,
        count_as_played: bool,
    ) -> bool {
        if self.queued.is_empty() {
            return false;
        }
        let (sink, master_volume) = self.state.lock().map_or((None, 1.0), |guard| {
            (guard.pcm_sink(), guard.effective_master_volume())
        });
        let paced = count_as_played && sink.as_ref().is_some_and(|s| s.paces_buffer_release());
        if paced {
            let Some(s) = &sink else {
                return false;
            };
            for idx in 0..self.queued.len() {
                if let Some(buf) = self.queued.get(idx).copied()
                    && !buf.submitted_to_sink
                {
                    self.submit_buffer_to_sink(ctx, s, &buf, master_volume);
                    if let Some(slot) = self.queued.get_mut(idx) {
                        slot.submitted_to_sink = true;
                    }
                }
            }
            let ready = s.take_released_buffer_count().min(self.queued.len());
            if ready == 0 {
                return false;
            }
            for _ in 0..ready {
                if let Some(buf) = self.queued.pop_front() {
                    self.played_samples = self.played_samples.saturating_add(buf.sample_count);
                    self.released.push_back(buf.client_ptr);
                }
            }
            if let Some(ev) = self.buffer_event {
                let _ = ctx.signal_event(ev);
            }
            return true;
        }
        if count_as_played && self.paced_by_guest_clock() {
            if let Some(s) = &sink {
                for idx in 0..self.queued.len() {
                    if let Some(buf) = self.queued.get(idx).copied()
                        && !buf.submitted_to_sink
                    {
                        self.submit_buffer_to_sink(ctx, s, &buf, master_volume);
                        if let Some(slot) = self.queued.get_mut(idx) {
                            slot.submitted_to_sink = true;
                        }
                    }
                }
            }
            return self.advance_guest_clock_playback(ctx);
        }
        self.playback_end_tick = 0;
        let mut instant_count = 0_u64;
        while let Some(buf) = self.queued.pop_front() {
            if count_as_played {
                self.played_samples = self.played_samples.saturating_add(buf.sample_count);
                if let Some(s) = &sink
                    && !buf.submitted_to_sink
                {
                    self.submit_buffer_to_sink(ctx, s, &buf, master_volume);
                }
                instant_count = instant_count.saturating_add(1);
            }
            self.released.push_back(buf.client_ptr);
        }
        if instant_count != 0
            && let Ok(mut guard) = self.state.lock()
        {
            guard.audout_instant_releases =
                guard.audout_instant_releases.saturating_add(instant_count);
        }
        if let Some(ev) = self.buffer_event {
            let _ = ctx.signal_event(ev);
        }
        true
    }

    fn handle_append_buffer(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        auto: bool,
    ) -> IpcResponse {
        let Ok(client_ptr) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(buf_bytes) = select_in_buffer(req, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        if buf_bytes.len() < AUDIO_OUT_BUFFER_STRUCT_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        if self.total_buffers() >= AUDIO_OUT_MAX_BUFFERS {
            return IpcResponse::err(AUDIO_RESULT_BUFFER_COUNT_REACHED);
        }
        let Ok(data_addr) = read_u64_le(buf_bytes, 0x08) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let Ok(data_size) = read_u64_le(buf_bytes, 0x18) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let bytes_per_sample = u64::from(self.channel_count).saturating_mul(2);
        let sample_count = data_size.checked_div(bytes_per_sample).unwrap_or(0);
        self.queued.push_back(QueuedAudioOutBuffer {
            client_ptr,
            data_addr,
            data_size,
            sample_count,
            submitted_to_sink: false,
            due_tick: None,
        });
        if self.started {
            let _ = self.drain_queued_to_released(ctx, true);
        }
        IpcResponse::ok()
    }

    fn handle_register_buffer_event(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let ev = if let Some(existing) = self.buffer_event {
            existing
        } else {
            match ctx.create_owned_event(!self.released.is_empty()) {
                Ok(h) => {
                    self.buffer_event = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        // A client may register after starting playback.
        self.poll_paced_sink(ctx);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(ev)],
            always_move_handles: false,
        }
    }

    fn handle_get_released_buffers(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        auto: bool,
    ) -> IpcResponse {
        self.poll_paced_sink(ctx);
        let Some(slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec());
        };
        let cap = match slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        let max_entries = (cap / 8).min(self.released.len());
        let mut payload = Vec::with_capacity(max_entries.saturating_mul(8));
        let mut count = 0_u32;
        for _ in 0..max_entries {
            let Some(ptr) = self.released.pop_front() else {
                break;
            };
            payload.extend_from_slice(&ptr.to_le_bytes());
            count = count.saturating_add(1);
        }
        let mut resp = IpcResponse::ok_raw(count.to_le_bytes().to_vec());
        // Clients may read the first tag even when `count == 0`: clear slot 0 without allocating
        // for an arbitrarily large guest output descriptor.
        if payload.is_empty() && cap >= 8 {
            payload.resize(8, 0);
        }
        if !payload.is_empty() {
            attach_out_buffer(&mut resp, slot, payload);
        }
        resp
    }
}

impl ServiceHandler for AudioOut {
    crate::ipc::saved_service!(AudioOut);

    fn service_name(&self) -> &'static str {
        "audout:u"
    }

    fn interface_name(&self) -> &'static str {
        "audout:u::IAudioOut"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDOUT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let resp = match req.cmd_id {
            0 => {
                let st = if self.started {
                    AUDIO_OUT_STATE_STARTED
                } else {
                    AUDIO_OUT_STATE_STOPPED
                };
                IpcResponse::ok_raw(st.to_le_bytes().to_vec())
            }
            1 => {
                if self.started {
                    return IpcResponse::err(AUDIO_RESULT_OPERATION_FAILED);
                }
                self.started = true;
                let _ = self.drain_queued_to_released(ctx, true);
                IpcResponse::ok()
            }
            2 => {
                self.started = false;
                self.clear_sink_stream();
                self.discard_paced_sink_releases();
                let _ = self.drain_queued_to_released(ctx, false);
                IpcResponse::ok()
            }
            3 => self.handle_append_buffer(ctx, req, false),
            4 => self.handle_register_buffer_event(ctx),
            5 => self.handle_get_released_buffers(ctx, req, false),
            6 => {
                let Ok(ptr) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let found =
                    self.queued.iter().any(|b| b.client_ptr == ptr) || self.released.contains(&ptr);
                IpcResponse::ok_raw(vec![u8::from(found)])
            }
            7 => self.handle_append_buffer(ctx, req, true),
            8 => self.handle_get_released_buffers(ctx, req, true),
            9 => {
                // GetAudioOutBufferCount returns queued buffers only (excluding released).
                self.poll_paced_sink(ctx);
                let count = u32::try_from(self.queued.len()).unwrap_or(u32::MAX);
                IpcResponse::ok_raw(count.to_le_bytes().to_vec())
            }
            10 => {
                self.poll_paced_sink(ctx);
                IpcResponse::ok_raw(self.played_samples.to_le_bytes().to_vec())
            }
            11 => {
                // FlushAudioOutBuffers returns false without draining when Stopped; when Started,
                // drains queued -> released (signaling event if any moved) and returns true.
                if !self.started {
                    return IpcResponse::ok_raw(vec![0]);
                }
                self.clear_sink_stream();
                self.discard_paced_sink_releases();
                let _ = self.drain_queued_to_released(ctx, false);
                IpcResponse::ok_raw(vec![1])
            }
            12 => {
                let Ok(vol) = read_f32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !vol.is_finite() || vol < 0.0 {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                self.volume = vol;
                IpcResponse::ok()
            }
            13 => IpcResponse::ok_raw(self.volume.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        };
        self.sync_buffer_event_timer(ctx);
        resp
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        self.clear_sink_stream();
        self.cancel_scheduled_release();
        if let Some(ev) = self.buffer_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if let Ok(mut guard) = self.state.lock() {
            guard.audout_open_sessions = guard.audout_open_sessions.saturating_sub(1);
        }
    }
}

/// Horizon OS `audren:u` (`audren:u::IAudioRendererManager`) service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioRendererManager {
    state: Arc<Mutex<AudioState>>,
}

impl Default for AudioRendererManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioRendererManager {
    /// Creates an `audren:u` manager with fresh per-session [`AudioState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(AudioState::new())))
    }

    /// Creates an `audren:u` manager sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }

    fn handle_open_renderer(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let params = match AudioRendererParams::parse(req.raw_in) {
            Ok(p) => p,
            Err(rc) => return IpcResponse::err(rc),
        };
        let required_size = match calc_work_buffer_size(&params) {
            Ok(sz) => sz,
            Err(rc) => return IpcResponse::err(rc),
        };
        if req.raw_in.len() >= 0x40
            && let Ok(tmem_size) = read_u64_le(req.raw_in, 0x38)
            && tmem_size > 0
            && tmem_size < required_size
        {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if guard.audren_open_sessions >= AUDIO_RENDERER_MAX_SESSIONS {
                return IpcResponse::err(AUDIO_RESULT_OUT_OF_SESSIONS);
            }
            guard.audren_open_sessions = guard.audren_open_sessions.saturating_add(1);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(AudioRenderer::new(
                Arc::clone(&self.state),
                params,
            )))],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for AudioRendererManager {
    crate::ipc::saved_service!(AudioRendererManager);

    fn service_name(&self) -> &'static str {
        "audren:u"
    }

    fn interface_name(&self) -> &'static str {
        "audren:u::IAudioRendererManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDREN_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 3 => self.handle_open_renderer(req),
            1 => {
                let params = match AudioRendererParams::parse(req.raw_in) {
                    Ok(p) => p,
                    Err(rc) => return IpcResponse::err(rc),
                };
                match calc_work_buffer_size(&params) {
                    Ok(sz) => IpcResponse::ok_raw(sz.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            2 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(AudioDevice::new(
                    Arc::clone(&self.state),
                    REV1_MAGIC,
                )))],
                always_move_handles: false,
            },
            4 => {
                let Ok(revision) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if decode_audio_revision(revision).is_none() {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_REVISION);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(AudioDevice::new(
                        Arc::clone(&self.state),
                        revision,
                    )))],
                    always_move_handles: false,
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `audren:u::IAudioRenderer` sub-interface handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioRenderer {
    state: Arc<Mutex<AudioState>>,
    params: AudioRendererParams,
    stream_id: u32,
    core: Arc<Mutex<AudioRendererCore>>,
    active: bool,
    rendering_time_limit: u32,
    voice_drop_param: f32,
    update_count: u64,
    render_count: u64,
    next_render_tick: Option<u64>,
    memory_pool_states: Vec<u32>,
    system_event: Option<KernelObjectHandle>,
}

impl AudioRenderer {
    fn new(state: Arc<Mutex<AudioState>>, params: AudioRendererParams) -> Self {
        let stream_id = state.lock().map_or(1, |mut g| g.allocate_stream_id());
        let core = Arc::new(Mutex::new(AudioRendererCore::new(params, stream_id)));
        Self {
            state,
            params,
            stream_id,
            core,
            active: false,
            rendering_time_limit: 100,
            voice_drop_param: 1.0,
            update_count: 0,
            render_count: 0,
            next_render_tick: None,
            memory_pool_states: Vec::new(),
            system_event: None,
        }
    }

    fn clear_sink_stream(&self) {
        if let Some(sink) = self.state.lock().ok().and_then(|g| g.pcm_sink()) {
            sink.clear_stream(self.stream_id);
        }
    }

    fn paced_by_guest_clock(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|guard| guard.timeline.is_some())
    }

    /// Computes how many 5 ms DSP audio frames are due on the guest clock for this `RequestUpdate`.
    ///
    /// On real Horizon OS, the ADSP renders on a fixed 5 ms tick rather than on every IPC call.
    /// Early back-to-back `RequestUpdate` calls (e.g. `SQEX::Sd::Driver` polling/refilling before
    /// `WaitSystemEvent`) must update parameters and return `OutStatus` without prematurely
    /// consuming wavebuffers or triggering a tight spin-loop.
    fn take_due_render_frames(&mut self, ctx: &IpcContext<'_>) -> u32 {
        if !self.active {
            return 0;
        }
        if !self.paced_by_guest_clock() {
            return 1;
        }
        let now = ctx.system_tick();
        let period = samples_to_ticks(
            u64::from(self.params.sample_count),
            self.params.sample_rate,
            ctx.cntfrq_hz(),
        );
        let next_due = self.next_render_tick.unwrap_or(now);
        if now < next_due {
            return 0;
        }
        let behind = now.saturating_sub(next_due);
        let elapsed_periods = behind.checked_div(period).unwrap_or(0);
        if elapsed_periods >= 4 {
            // Long stall (e.g. shader compilation): resync cleanly with a bounded 2-frame catch-up.
            self.next_render_tick = Some(now.saturating_add(period));
            return 2;
        }
        let due = u32::try_from(elapsed_periods.saturating_add(1))
            .unwrap_or(1)
            .min(2);
        let advanced = next_due.saturating_add(period.saturating_mul(u64::from(due)));
        self.next_render_tick = Some(if advanced > now {
            advanced
        } else {
            now.saturating_add(period)
        });
        due
    }

    /// Fires the rendering event once per audio frame while the renderer runs, as the DSP does.
    fn sync_frame_timer(&self, ctx: &IpcContext<'_>) {
        let Some(event) = self.system_event else {
            return;
        };
        if let Ok(mut guard) = self.state.lock()
            && let Some(timeline) = guard.timeline.as_mut()
        {
            if self.active {
                let period = samples_to_ticks(
                    u64::from(self.params.sample_count),
                    self.params.sample_rate,
                    ctx.cntfrq_hz(),
                );
                timeline.schedule(event, ctx.system_tick().saturating_add(period), period);
            } else {
                timeline.cancel(event);
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "audren RequestUpdate computes section header sizes and pool state transitions in one pass"
    )]
    fn handle_request_update(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        auto: bool,
    ) -> IpcResponse {
        const BEHAVIOR_OUT_STATUS_SIZE: usize = 0xB0;
        const MEMORY_POOL_IN_PARAM_SIZE: usize = 0x20;
        const MEMORY_POOL_OUT_STATUS_SIZE: usize = 0x10;
        const VOICE_OUT_STATUS_SIZE: usize = 0x10;
        const SINK_OUT_STATUS_SIZE: usize = 0x20;
        const PERF_OUT_STATUS_SIZE: usize = 0x10;
        const RENDER_INFO_OUT_SIZE: usize = 0x10;
        const POOL_STATE_REQUEST_DETACH: u32 = 2;
        const POOL_STATE_DETACHED: u32 = 3;
        const POOL_STATE_REQUEST_ATTACH: u32 = 4;
        const POOL_STATE_ATTACHED: u32 = 5;

        let Some(in_buf) = select_in_buffer(req, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        if in_buf.len() < AUDIO_UPDATE_DATA_HEADER_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INVALID_UPDATE_INFO);
        }
        let Ok(in_rev) = read_u32_le(in_buf, 0) else {
            return IpcResponse::err(AUDIO_RESULT_INVALID_UPDATE_INFO);
        };
        let Some(rev) = decode_audio_revision(in_rev) else {
            return IpcResponse::err(AUDIO_RESULT_INVALID_REVISION);
        };
        let in_behaviour_size =
            usize::try_from(read_u32_le(in_buf, 0x04).unwrap_or(0)).unwrap_or(0);
        let in_pool_size = usize::try_from(read_u32_le(in_buf, 0x08).unwrap_or(0)).unwrap_or(0);
        let in_voices_size = usize::try_from(read_u32_le(in_buf, 0x0C).unwrap_or(0)).unwrap_or(0);
        let in_effects_size = usize::try_from(read_u32_le(in_buf, 0x14).unwrap_or(0)).unwrap_or(0);
        let in_sinks_size = usize::try_from(read_u32_le(in_buf, 0x1C).unwrap_or(0)).unwrap_or(0);
        let in_perf_size = usize::try_from(read_u32_le(in_buf, 0x20).unwrap_or(0)).unwrap_or(0);

        let Some(out_slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let out_cap = match out_slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        if out_cap < AUDIO_UPDATE_DATA_HEADER_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        let perf_slot = select_out_buffer(req, 1, auto);
        let perf_cap = match perf_slot {
            Some(OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c)) => c,
            None => 0,
        };
        if out_cap > MAX_BUFFER_COPY_BYTES_PER_DESC
            || perf_cap > MAX_BUFFER_COPY_BYTES_PER_DESC
            || out_cap
                .checked_add(perf_cap)
                .is_none_or(|total| total > MAX_BUFFER_COPY_BYTES_TOTAL)
        {
            return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
        }

        let pool_count = in_pool_size / MEMORY_POOL_IN_PARAM_SIZE;
        let out_pool_size = pool_count.saturating_mul(MEMORY_POOL_OUT_STATUS_SIZE);
        let out_voices_size = if in_voices_size > 0 {
            usize::try_from(self.params.voices)
                .unwrap_or(0)
                .saturating_mul(VOICE_OUT_STATUS_SIZE)
        } else {
            0
        };
        let effect_out_stride = if rev >= 9 { 0x90 } else { 0x10 };
        let out_effects_size = if in_effects_size > 0 {
            usize::try_from(self.params.effects)
                .unwrap_or(0)
                .saturating_mul(effect_out_stride)
        } else {
            0
        };
        let out_sinks_size = if in_sinks_size > 0 {
            usize::try_from(self.params.sinks)
                .unwrap_or(0)
                .saturating_mul(SINK_OUT_STATUS_SIZE)
        } else {
            0
        };
        let out_perf_size = if in_perf_size > 0 {
            PERF_OUT_STATUS_SIZE
        } else {
            0
        };
        let out_behaviour_size = if in_behaviour_size > 0 {
            BEHAVIOR_OUT_STATUS_SIZE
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
        if total_out_size > out_cap {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }

        // When a host PCM sink is attached, defer full DSP parsing, wavebuffer decoding,
        // mixing, and OutStatus generation to IPC Step 3 (outside KernelLock).
        let dsp_sink_cfg = self.state.lock().ok().and_then(|g| {
            g.pcm_sink()
                .map(|s| (s, g.device_volumes, g.effective_master_volume()))
        });
        if let Some((sink, device_volumes, master_volume)) = dsp_sink_cfg {
            let frames_to_render = self.take_due_render_frames(ctx);
            ctx.defer_audren_update(PendingAudrenUpdate {
                core: Arc::clone(&self.core),
                in_buf: in_buf.to_vec(),
                out_cap,
                out_is_c: matches!(out_slot, OutBufferSlot::C(..)),
                active: self.active,
                frames_to_render,
                device_volumes,
                master_volume,
                sink,
            });
            self.update_count = self.update_count.saturating_add(1);
            self.render_count = self
                .render_count
                .saturating_add(u64::from(frames_to_render));
            if let Some(ev) = self.system_event {
                if self.paced_by_guest_clock() {
                    // Matches Horizon OS / Vibeden System::Update: clear adsp_rendered_event so
                    // WaitSystemEvent blocks until the 5 ms audio-frame timer fires again.
                    let _ = ctx.clear_event(ev);
                } else {
                    let _ = ctx.signal_event(ev);
                }
            }
            let mut resp = IpcResponse::ok();
            // 1-byte placeholder registers the guest output VA in Step 2 so Step 3 overrides it.
            attach_out_buffer(&mut resp, out_slot, vec![0u8; 1]);
            if let Some(slot) = perf_slot {
                attach_out_buffer(&mut resp, slot, vec![0u8; perf_cap]);
            }
            return resp;
        }

        // Headless fast path (`--audio off`): write header + memory pool states with zero DSP cost.
        let mut out_payload = vec![0u8; out_cap];
        let write_hdr_u32 = |buf: &mut [u8], off: usize, val: usize| {
            let v = u32::try_from(val).unwrap_or(u32::MAX);
            if let Some(dst) = buf.get_mut(off..off.saturating_add(4)) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        };
        if let Some(rev_dst) = out_payload.get_mut(0x00..0x04) {
            rev_dst.copy_from_slice(&in_rev.to_le_bytes());
        }
        write_hdr_u32(&mut out_payload, 0x04, out_behaviour_size);
        write_hdr_u32(&mut out_payload, 0x08, out_pool_size);
        write_hdr_u32(&mut out_payload, 0x0C, out_voices_size);
        write_hdr_u32(&mut out_payload, 0x14, out_effects_size);
        write_hdr_u32(&mut out_payload, 0x1C, out_sinks_size);
        write_hdr_u32(&mut out_payload, 0x20, out_perf_size);
        write_hdr_u32(&mut out_payload, 0x28, out_render_info_size);
        write_hdr_u32(&mut out_payload, 0x3C, total_out_size);

        if self.memory_pool_states.len() < pool_count {
            self.memory_pool_states.resize(pool_count, 0);
        }
        let in_pools_base = AUDIO_UPDATE_DATA_HEADER_SIZE.saturating_add(in_behaviour_size);
        let out_pools_base = AUDIO_UPDATE_DATA_HEADER_SIZE;
        for i in 0..pool_count {
            let in_off = in_pools_base.saturating_add(i.saturating_mul(MEMORY_POOL_IN_PARAM_SIZE));
            let in_state = read_u32_le(in_buf, in_off.saturating_add(0x10)).unwrap_or(0);
            let new_state = match in_state {
                POOL_STATE_REQUEST_ATTACH => POOL_STATE_ATTACHED,
                POOL_STATE_REQUEST_DETACH => POOL_STATE_DETACHED,
                _ => self.memory_pool_states.get(i).copied().unwrap_or(0),
            };
            if let Some(slot) = self.memory_pool_states.get_mut(i) {
                *slot = new_state;
            }
            let out_off =
                out_pools_base.saturating_add(i.saturating_mul(MEMORY_POOL_OUT_STATUS_SIZE));
            if let Some(dst) = out_payload.get_mut(out_off..out_off.saturating_add(4)) {
                dst.copy_from_slice(&new_state.to_le_bytes());
            }
        }

        if out_render_info_size > 0 {
            let render_info_off = total_out_size.saturating_sub(out_render_info_size);
            if let Some(dst) =
                out_payload.get_mut(render_info_off..render_info_off.saturating_add(8))
            {
                dst.copy_from_slice(&self.render_count.to_le_bytes());
            }
        }

        self.update_count = self.update_count.saturating_add(1);
        self.render_count = self.render_count.saturating_add(1);
        if let Some(ev) = self.system_event {
            if self.paced_by_guest_clock() {
                let _ = ctx.clear_event(ev);
            } else {
                let _ = ctx.signal_event(ev);
            }
        }

        let mut resp = IpcResponse::ok();
        attach_out_buffer(&mut resp, out_slot, out_payload);
        if let Some(slot) = perf_slot {
            attach_out_buffer(&mut resp, slot, vec![0u8; perf_cap]);
        }
        resp
    }
}

impl ServiceHandler for AudioRenderer {
    crate::ipc::saved_service!(AudioRenderer);

    fn service_name(&self) -> &'static str {
        "audren:u"
    }

    fn interface_name(&self) -> &'static str {
        "audren:u::IAudioRenderer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDREN_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw(self.params.sample_rate.to_le_bytes().to_vec()),
            1 => IpcResponse::ok_raw(self.params.sample_count.to_le_bytes().to_vec()),
            2 => IpcResponse::ok_raw(self.params.mixes.to_le_bytes().to_vec()),
            3 => {
                let state = u32::from(!self.active);
                IpcResponse::ok_raw(state.to_le_bytes().to_vec())
            }
            4 => self.handle_request_update(ctx, req, false),
            5 => {
                self.active = true;
                self.next_render_tick = Some(ctx.system_tick());
                if let Some(ev) = self.system_event {
                    let _ = ctx.signal_event(ev);
                }
                self.sync_frame_timer(ctx);
                IpcResponse::ok()
            }
            6 => {
                self.active = false;
                self.next_render_tick = None;
                self.clear_sink_stream();
                self.sync_frame_timer(ctx);
                IpcResponse::ok()
            }
            7 => {
                if self.params.execution_mode == 1 {
                    return IpcResponse::err(AUDIO_RESULT_NOT_SUPPORTED);
                }
                let ev = if let Some(existing) = self.system_event {
                    existing
                } else {
                    match ctx.create_owned_event(true) {
                        Ok(h) => {
                            self.system_event = Some(h);
                            self.sync_frame_timer(ctx);
                            h
                        }
                        Err(rc) => return IpcResponse::err(rc),
                    }
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopyHandle(ev)],
                    always_move_handles: false,
                }
            }
            8 => {
                let Ok(limit) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if limit == 0 || limit > 100 {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                self.rendering_time_limit = limit;
                IpcResponse::ok()
            }
            9 => IpcResponse::ok_raw(self.rendering_time_limit.to_le_bytes().to_vec()),
            10 => self.handle_request_update(ctx, req, true),
            11 => {
                self.render_count = self.render_count.saturating_add(1);
                if let Some(ev) = self.system_event {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse::ok()
            }
            12 => {
                let Ok(param) = read_f32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !param.is_finite() {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                self.voice_drop_param = param;
                IpcResponse::ok()
            }
            13 => IpcResponse::ok_raw(self.voice_drop_param.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        self.active = false;
        self.next_render_tick = None;
        self.clear_sink_stream();
        self.sync_frame_timer(ctx);
        if let Some(ev) = self.system_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if let Ok(mut guard) = self.state.lock() {
            guard.audren_open_sessions = guard.audren_open_sessions.saturating_sub(1);
        }
    }
}

/// Horizon OS `audren:u::IAudioDevice` sub-interface handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioDevice {
    state: Arc<Mutex<AudioState>>,
    revision: u32,
    system_event: Option<KernelObjectHandle>,
    input_event: Option<KernelObjectHandle>,
    output_event: Option<KernelObjectHandle>,
    output_notifications: BTreeMap<u64, KernelObjectHandle>,
    auto_tune_enabled: bool,
}

impl AudioDevice {
    fn new(state: Arc<Mutex<AudioState>>, revision: u32) -> Self {
        Self {
            state,
            revision,
            system_event: None,
            input_event: None,
            output_event: None,
            output_notifications: BTreeMap::new(),
            auto_tune_enabled: false,
        }
    }

    fn device_index(name: &str) -> Option<usize> {
        AUDIO_DEVICE_NAMES.iter().position(|&d| d == name)
    }

    fn handle_list_devices(req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let Some(slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::ok_raw(0_i32.to_le_bytes().to_vec());
        };
        let cap = match slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        let max_names = (cap / AUDIO_DEVICE_NAME_SIZE).min(AUDIO_DEVICE_NAMES.len());
        let mut payload = Vec::with_capacity(max_names.saturating_mul(AUDIO_DEVICE_NAME_SIZE));
        for &name in AUDIO_DEVICE_NAMES.iter().take(max_names) {
            payload.extend_from_slice(&encode_device_name(name));
        }
        let count = i32::try_from(max_names).unwrap_or(0);
        let mut resp = IpcResponse::ok_raw(count.to_le_bytes().to_vec());
        if !payload.is_empty() {
            attach_out_buffer(&mut resp, slot, payload);
        }
        resp
    }

    fn handle_set_volume(&self, req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let Ok(vol) = read_f32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !vol.is_finite() || vol < 0.0 {
            return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
        }
        let Some(in_buf) = select_in_buffer(req, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        if in_buf.len() < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        let name = decode_cstr(in_buf);
        if let Some(idx) = Self::device_index(&name)
            && let Ok(mut guard) = self.state.lock()
            && let Some(slot) = guard.device_volumes.get_mut(idx)
        {
            *slot = vol;
        }
        IpcResponse::ok()
    }

    fn handle_get_volume(&self, req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let Some(in_buf) = select_in_buffer(req, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        if in_buf.len() < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        let name = decode_cstr(in_buf);
        let vol = Self::device_index(&name)
            .and_then(|idx| {
                self.state
                    .lock()
                    .ok()
                    .and_then(|g| g.device_volumes.get(idx).copied())
            })
            .unwrap_or(1.0);
        IpcResponse::ok_raw(vol.to_le_bytes().to_vec())
    }

    fn handle_get_active_name(req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let Some(slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let cap = match slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        if cap < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        let mut resp = IpcResponse::ok();
        attach_out_buffer(
            &mut resp,
            slot,
            encode_device_name(ACTIVE_AUDIO_DEVICE_NAME).to_vec(),
        );
        resp
    }

    fn ensure_event(
        slot: &mut Option<KernelObjectHandle>,
        ctx: &mut IpcContext<'_>,
        signaled: bool,
    ) -> IpcResponse {
        let ev = if let Some(existing) = *slot {
            existing
        } else {
            match ctx.create_owned_event(signaled) {
                Ok(h) => {
                    *slot = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(ev)],
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for AudioDevice {
    crate::ipc::saved_service!(AudioDevice);

    fn service_name(&self) -> &'static str {
        "audren:u"
    }

    fn interface_name(&self) -> &'static str {
        "audren:u::IAudioDevice"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDIO_DEVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let _ = self.revision;
        match req.cmd_id {
            0 | 14 => Self::handle_list_devices(req, false),
            1 => self.handle_set_volume(req, false),
            2 => self.handle_get_volume(req, false),
            3 | 13 => Self::handle_get_active_name(req, false),
            4 => Self::ensure_event(&mut self.system_event, ctx, true),
            5 => {
                let channels = self
                    .state
                    .lock()
                    .map_or(AUDIO_OUT_DEFAULT_CHANNELS, |g| g.active_channel_count);
                IpcResponse::ok_raw(channels.to_le_bytes().to_vec())
            }
            6 => Self::handle_list_devices(req, true),
            7 => self.handle_set_volume(req, true),
            8 => self.handle_get_volume(req, true),
            10 => Self::handle_get_active_name(req, true),
            11 => Self::ensure_event(&mut self.input_event, ctx, false),
            12 => Self::ensure_event(&mut self.output_event, ctx, true),
            17 => {
                let Ok(notification_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if self.output_notifications.contains_key(&notification_id) {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                if self.output_notifications.len() >= MAX_AUDIO_DEVICE_NOTIFICATIONS {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                let Ok(ev) = ctx.create_owned_event(false) else {
                    return IpcResponse::err(AUDIO_RESULT_OPERATION_FAILED);
                };
                self.output_notifications.insert(notification_id, ev);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopyHandle(ev)],
                    always_move_handles: false,
                }
            }
            18 => {
                let Ok(notification_id) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(ev) = self.output_notifications.remove(&notification_id) else {
                    return IpcResponse::err(AUDIO_RESULT_NOT_FOUND);
                };
                let _ = ctx.release_service_ref(ev);
                IpcResponse::ok()
            }
            19 => {
                let Some(&enabled) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.auto_tune_enabled = enabled != 0;
                IpcResponse::ok()
            }
            20 => IpcResponse::ok_raw(vec![u8::from(self.auto_tune_enabled)]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.system_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if let Some(ev) = self.input_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if let Some(ev) = self.output_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        let notifications = std::mem::take(&mut self.output_notifications);
        for (_, ev) in notifications {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS `audctl` (`audctl::IAudioController`) service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioControllerService {
    state: Arc<Mutex<AudioState>>,
    notification_event: Option<KernelObjectHandle>,
}

impl Default for AudioControllerService {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioControllerService {
    /// Creates an `audctl` service handler with fresh per-session [`AudioState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(AudioState::new())))
    }

    /// Creates an `audctl` service handler sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self {
            state,
            notification_event: None,
        }
    }

    fn parse_target_idx(raw: &[u8]) -> Result<usize, ResultCode> {
        let target = read_u32_le(raw, 0)?;
        let idx = usize::try_from(target).map_err(|_| AUDIO_RESULT_INVALID_ARGUMENT)?;
        if idx >= AUDIO_CTL_TARGET_COUNT {
            return Err(AUDIO_RESULT_INVALID_ARGUMENT);
        }
        Ok(idx)
    }

    fn handle_mute_and_mode_cmd(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            4 => {
                let idx = match Self::parse_target_idx(req.raw_in) {
                    Ok(i) => i,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let muted = guard.ctl_muted.get(idx).copied().unwrap_or(false);
                IpcResponse::ok_raw(vec![u8::from(muted)])
            }
            5 => {
                let Some(&muted_raw) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(target) = read_u32_le(req.raw_in, 4) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(idx) = usize::try_from(target) else {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                };
                if idx >= AUDIO_CTL_TARGET_COUNT {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if let Some(slot) = guard.ctl_muted.get_mut(idx) {
                    *slot = muted_raw != 0;
                }
                IpcResponse::ok()
            }
            9 | 13 => {
                let idx = match Self::parse_target_idx(req.raw_in) {
                    Ok(i) => i,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let mode = if req.cmd_id == 9 {
                    guard.ctl_output_modes.get(idx).copied().unwrap_or(1)
                } else {
                    guard
                        .ctl_output_mode_settings
                        .get(idx)
                        .copied()
                        .unwrap_or(3)
                };
                IpcResponse::ok_raw(mode.to_le_bytes().to_vec())
            }
            10 | 14 => {
                let idx = match Self::parse_target_idx(req.raw_in) {
                    Ok(i) => i,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(mode) = read_u32_le(req.raw_in, 4) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if mode > 3 {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let table = if req.cmd_id == 10 {
                    &mut guard.ctl_output_modes
                } else {
                    &mut guard.ctl_output_mode_settings
                };
                if let Some(slot) = table.get_mut(idx) {
                    *slot = mode;
                }
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_headphone_and_speaker_cmd(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            17 => {
                let Ok(mode) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if mode > 1 {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.ctl_headphone_output_level_mode = mode;
                IpcResponse::ok()
            }
            18 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.ctl_headphone_output_level_mode.to_le_bytes().to_vec())
            }
            22 => IpcResponse::ok(),
            30 => {
                let Some(&enabled) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.ctl_speaker_auto_mute_enabled = enabled != 0;
                IpcResponse::ok()
            }
            31 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.ctl_speaker_auto_mute_enabled)])
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }
}

impl ServiceHandler for AudioControllerService {
    crate::ipc::saved_service!(AudioControllerService);

    fn service_name(&self) -> &'static str {
        "audctl"
    }

    fn interface_name(&self) -> &'static str {
        "audctl::IAudioController"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDCTL_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let idx = match Self::parse_target_idx(req.raw_in) {
                    Ok(i) => i,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let vol = guard
                    .ctl_volumes
                    .get(idx)
                    .copied()
                    .unwrap_or(AUDIO_CTL_VOLUME_MAX);
                IpcResponse::ok_raw(vol.to_le_bytes().to_vec())
            }
            1 => {
                let idx = match Self::parse_target_idx(req.raw_in) {
                    Ok(i) => i,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let Ok(raw_vol) = read_i32_le(req.raw_in, 4) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let clamped = raw_vol.clamp(AUDIO_CTL_VOLUME_MIN, AUDIO_CTL_VOLUME_MAX);
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if let Some(slot) = guard.ctl_volumes.get_mut(idx) {
                    *slot = clamped;
                }
                IpcResponse::ok()
            }
            2 => IpcResponse::ok_raw(AUDIO_CTL_VOLUME_MIN.to_le_bytes().to_vec()),
            3 => IpcResponse::ok_raw(AUDIO_CTL_VOLUME_MAX.to_le_bytes().to_vec()),
            4 | 5 | 9 | 10 | 13 | 14 => self.handle_mute_and_mode_cmd(req),
            12 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            17 | 18 | 22 | 30 | 31 => self.handle_headphone_and_speaker_cmd(req),
            32 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.ctl_active_target.to_le_bytes().to_vec())
            }
            34 => AudioDevice::ensure_event(&mut self.notification_event, ctx, false),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.notification_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS `audin:u` (`audin:u::IAudioInManager`) service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioInManager {
    state: Arc<Mutex<AudioState>>,
}

impl Default for AudioInManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInManager {
    /// Creates an `audin:u` manager with fresh per-session [`AudioState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(AudioState::new())))
    }

    /// Creates an `audin:u` manager sharing `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }

    fn handle_list_audio_ins(req: &IpcRequest<'_>, auto: bool) -> IpcResponse {
        let Some(slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec());
        };
        let cap = match slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        if cap < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec());
        }
        let mut resp = IpcResponse::ok_raw(1_u32.to_le_bytes().to_vec());
        attach_out_buffer(
            &mut resp,
            slot,
            encode_device_name(DEFAULT_DEVICE_IN_NAME).to_vec(),
        );
        resp
    }

    fn handle_open_audio_in(
        &self,
        req: &IpcRequest<'_>,
        auto: bool,
        protocol_specified: bool,
    ) -> IpcResponse {
        let param_offset: usize = if protocol_specified { 8 } else { 0 };
        let Ok(raw_rate) = read_u32_le(req.raw_in, param_offset) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(raw_channels) = read_u16_le(req.raw_in, param_offset.saturating_add(4)) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let sample_rate = if raw_rate == 0 {
            AUDIO_IN_DEFAULT_SAMPLE_RATE
        } else if raw_rate == AUDIO_IN_DEFAULT_SAMPLE_RATE {
            raw_rate
        } else {
            return IpcResponse::err(AUDIO_RESULT_INVALID_SAMPLE_RATE);
        };

        let channel_count = match raw_channels {
            0 => AUDIO_IN_DEFAULT_CHANNELS,
            1 | 2 => u32::from(raw_channels),
            _ => return IpcResponse::err(AUDIO_RESULT_INVALID_CHANNEL_COUNT),
        };

        let Some(out_slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let out_cap = match out_slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        if out_cap < AUDIO_DEVICE_NAME_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }

        {
            let Ok(mut guard) = self.state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if guard.audin_open_sessions >= AUDIO_IN_MAX_SESSIONS {
                return IpcResponse::err(AUDIO_RESULT_OUT_OF_SESSIONS);
            }
            guard.audin_open_sessions = guard.audin_open_sessions.saturating_add(1);
        }

        let mut raw_out = Vec::with_capacity(16);
        raw_out.extend_from_slice(&sample_rate.to_le_bytes());
        raw_out.extend_from_slice(&channel_count.to_le_bytes());
        raw_out.extend_from_slice(&AUDIO_SAMPLE_FORMAT_PCM_INT16.to_le_bytes());
        raw_out.extend_from_slice(&AUDIO_IN_STATE_STOPPED.to_le_bytes());

        let audio_in = AudioIn::new(Arc::clone(&self.state), sample_rate, channel_count);
        let mut resp = IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(audio_in))],
            always_move_handles: false,
        };
        attach_out_buffer(
            &mut resp,
            out_slot,
            encode_device_name(DEFAULT_DEVICE_IN_NAME).to_vec(),
        );
        resp
    }
}

impl ServiceHandler for AudioInManager {
    crate::ipc::saved_service!(AudioInManager);

    fn service_name(&self) -> &'static str {
        "audin:u"
    }

    fn interface_name(&self) -> &'static str {
        "audin:u::IAudioInManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDIN_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => Self::handle_list_audio_ins(req, false),
            1 => self.handle_open_audio_in(req, false, false),
            2 | 4 => Self::handle_list_audio_ins(req, true),
            3 => self.handle_open_audio_in(req, true, false),
            5 => self.handle_open_audio_in(req, true, true),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `audin:u::IAudioIn` sub-interface handler (silent capture).
#[derive(Debug, viberden_state::SaveState)]
pub struct AudioIn {
    state: Arc<Mutex<AudioState>>,
    _sample_rate: u32,
    _channel_count: u32,
    started: bool,
    gain: f32,
    buffer_event: Option<KernelObjectHandle>,
    queued: VecDeque<u64>,
    released: VecDeque<u64>,
}

impl AudioIn {
    fn new(state: Arc<Mutex<AudioState>>, sample_rate: u32, channel_count: u32) -> Self {
        Self {
            state,
            _sample_rate: sample_rate,
            _channel_count: channel_count,
            started: false,
            gain: 1.0,
            buffer_event: None,
            queued: VecDeque::new(),
            released: VecDeque::new(),
        }
    }

    fn drain_queued_to_released(&mut self, ctx: &mut IpcContext<'_>) {
        if self.queued.is_empty() {
            return;
        }
        while let Some(ptr) = self.queued.pop_front() {
            self.released.push_back(ptr);
        }
        if let Some(ev) = self.buffer_event {
            let _ = ctx.signal_event(ev);
        }
    }

    fn handle_append_buffer(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        auto: bool,
    ) -> IpcResponse {
        let Ok(client_ptr) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(in_buf) = select_in_buffer(req, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        if in_buf.len() < AUDIO_OUT_BUFFER_STRUCT_SIZE {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        }
        if self.queued.len().saturating_add(self.released.len()) >= AUDIO_IN_MAX_BUFFERS {
            return IpcResponse::err(AUDIO_RESULT_BUFFER_COUNT_REACHED);
        }
        if self.started {
            self.released.push_back(client_ptr);
            if let Some(ev) = self.buffer_event {
                let _ = ctx.signal_event(ev);
            }
        } else {
            self.queued.push_back(client_ptr);
        }
        IpcResponse::ok()
    }

    fn handle_get_released_buffers(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        auto: bool,
    ) -> IpcResponse {
        let Some(slot) = select_out_buffer(req, 0, auto) else {
            return IpcResponse::err(AUDIO_RESULT_INSUFFICIENT_BUFFER);
        };
        let cap = match slot {
            OutBufferSlot::B(_, c) | OutBufferSlot::C(_, c) => c,
        };
        let max_ptrs = cap / 8;
        let to_take = self.released.len().min(max_ptrs);
        let mut payload = Vec::with_capacity(to_take.saturating_mul(8));
        for _ in 0..to_take {
            if let Some(ptr) = self.released.pop_front() {
                payload.extend_from_slice(&ptr.to_le_bytes());
            }
        }
        if self.released.is_empty()
            && let Some(ev) = self.buffer_event
        {
            let _ = ctx.clear_event(ev);
        }
        let count = u32::try_from(to_take).unwrap_or(0);
        let mut resp = IpcResponse::ok_raw(count.to_le_bytes().to_vec());
        // Clients may read the first tag even when `count == 0`: clear slot 0 without allocating
        // for an arbitrarily large guest output descriptor.
        if payload.is_empty() && cap >= 8 {
            payload.resize(8, 0);
        }
        if !payload.is_empty() {
            attach_out_buffer(&mut resp, slot, payload);
        }
        resp
    }
}

impl ServiceHandler for AudioIn {
    crate::ipc::saved_service!(AudioIn);

    fn service_name(&self) -> &'static str {
        "audin:u"
    }

    fn interface_name(&self) -> &'static str {
        "audin:u::IAudioIn"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        AUDIN_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let st = if self.started {
                    AUDIO_IN_STATE_STARTED
                } else {
                    AUDIO_IN_STATE_STOPPED
                };
                IpcResponse::ok_raw(st.to_le_bytes().to_vec())
            }
            1 => {
                if self.started {
                    return IpcResponse::err(AUDIO_RESULT_OPERATION_FAILED);
                }
                self.started = true;
                self.drain_queued_to_released(ctx);
                IpcResponse::ok()
            }
            2 => {
                self.started = false;
                self.drain_queued_to_released(ctx);
                IpcResponse::ok()
            }
            3 | 7 => self.handle_append_buffer(ctx, req, false),
            4 => AudioDevice::ensure_event(&mut self.buffer_event, ctx, !self.released.is_empty()),
            5 => self.handle_get_released_buffers(ctx, req, false),
            6 => {
                let Ok(ptr) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let found = self.queued.contains(&ptr) || self.released.contains(&ptr);
                IpcResponse::ok_raw(vec![u8::from(found)])
            }
            8 | 10 => self.handle_append_buffer(ctx, req, true),
            9 => self.handle_get_released_buffers(ctx, req, true),
            11 => {
                let count = u32::try_from(self.queued.len()).unwrap_or(u32::MAX);
                IpcResponse::ok_raw(count.to_le_bytes().to_vec())
            }
            12 => {
                let Ok(gain) = read_f32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !gain.is_finite() || gain < 0.0 {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                self.gain = gain;
                IpcResponse::ok()
            }
            13 => IpcResponse::ok_raw(self.gain.to_le_bytes().to_vec()),
            14 => {
                if !self.started {
                    return IpcResponse::ok_raw(vec![0]);
                }
                self.drain_queued_to_released(ctx);
                IpcResponse::ok_raw(vec![1])
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.buffer_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if let Ok(mut guard) = self.state.lock() {
            guard.audin_open_sessions = guard.audin_open_sessions.saturating_sub(1);
        }
    }
}

/// Switch 2 (`NX2`) sysmix minimum ring buffer size (`WriteIndexOffset + 4 = 0x1008`).
pub const NX2_SYSMIX_MIN_BUFFER_SIZE: u64 = 0x1008;
/// Switch 2 (`NX2`) sysmix base data offset inside a stream ring buffer (`0x1040`).
pub const NX2_SYSMIX_DATA_OFFSET: u64 = 0x1040;
/// Switch 2 (`NX2`) sysmix extended data offset increment when open flag bit 0 is set (`0x80`).
pub const NX2_SYSMIX_DATA_OFFSET_EXTENDED: u64 = 0x80;
/// Switch 2 (`NX2`) virtual audio device property block size (`0x228`).
pub const NX2_AUDIO_PROPERTY_BLOCK_SIZE: usize = 0x228;
const NX2_VIRTUAL_DEVICE_NAME: &str = "AudioVirtualOutput0";
const NX2_SYSMIX_MAX_FRAMES: u32 = 48_000;
const NX2_SYSMIX_MAX_CHANNELS: u32 = 8;

/// Static command table for `auddmg:u::INx2AudioDeviceManagerService`.
pub const NX2_AUDDMG_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "OpenVirtualDeviceManager",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `auddmg:u::INx2AudioVirtualDeviceManager`.
pub const NX2_AUDDMG_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "ListVirtualOutputDevices",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "GetDefaultVirtualOutputDevice",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 300,
        name: "IsVirtualOutputDeviceStreamFormatSupported",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 401,
        name: "GetVirtualOutputDeviceProperties",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 500,
        name: "AcquireVirtualOutputDeviceStateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 700,
        name: "AttachStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 800,
        name: "DetachStream",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audsmx:u::INx2AudioSoundMixerService`.
pub const NX2_AUDSMX_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "OpenUserSession",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `audsmx:u::INx2SysmixUserSession`.
pub const NX2_AUDSMX_SESSION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CreateStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "EngageStreams",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "DisengageStreams",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `audsmx:u::INx2SysmixStreamSession`.
pub const NX2_AUDSMX_STREAM_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "OpenStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "CloseStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetStreamState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetStreamGain",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "SetStreamGain",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "AcquireStreamStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "ReleaseStreamStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "AcquireStreamDataEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "ReleaseStreamDataEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "ClockStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "PrimeStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "PurgeStream",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "RenameStream",
        status: ServiceCmdStatus::Implemented,
    },
];

#[derive(Debug, Clone, viberden_state::SaveState)]
struct Nx2SysmixStream {
    buffer: u64,
    size: u64,
    sample_type: u32,
    channels: u32,
    sample_rate: u32,
    frames: u32,
    data_offset: u64,
    open: bool,
    engaged: bool,
    data_mode: u32,
    data_threshold: i32,
    gain: f32,
    state_event: Option<KernelObjectHandle>,
    data_event: Option<KernelObjectHandle>,
}

/// Returns the sample size in bytes for a Switch 2 sysmix sample type (`2 = PCM16`, `5 = f32`).
#[must_use]
pub const fn nx2_sysmix_sample_bytes(sample_type: u32) -> u32 {
    match sample_type {
        2 => 2,
        5 => 4,
        _ => 0,
    }
}

/// Validates a Switch 2 `audsmx:u` ring-buffer address and size (`>= 0x1008`, 4-byte aligned, no wrap).
#[must_use]
pub const fn nx2_sysmix_buffer_usable(buffer: u64, size: u64) -> bool {
    size >= NX2_SYSMIX_MIN_BUFFER_SIZE
        && buffer.checked_add(size).is_some()
        && buffer.is_multiple_of(4)
}

/// Validates Switch 2 `audsmx:u` `OpenStream` parameters against the ring-buffer size.
#[must_use]
pub const fn nx2_sysmix_open_valid(
    sample_type: u32,
    channels: u32,
    frames: u32,
    data_offset: u64,
    buffer_size: u64,
) -> bool {
    if frames == 0
        || frames > NX2_SYSMIX_MAX_FRAMES
        || channels == 0
        || channels > NX2_SYSMIX_MAX_CHANNELS
    {
        return false;
    }
    let bytes = nx2_sysmix_sample_bytes(sample_type);
    if bytes == 0 {
        return true;
    }
    let cap = (frames as u64).saturating_add(1);
    let Some(frame_channels) = cap.checked_mul(channels as u64) else {
        return false;
    };
    let Some(ring_bytes) = frame_channels.checked_mul(bytes as u64) else {
        return false;
    };
    match data_offset.checked_add(ring_bytes) {
        Some(total) => total <= buffer_size,
        None => false,
    }
}

fn nx2_copy_device_name(dst: &mut [u8], name: &str) {
    let max_copy = AUDIO_DEVICE_NAME_SIZE.saturating_sub(1).min(dst.len());
    let src = name.as_bytes();
    let n = src.len().min(max_copy);
    if let (Some(d), Some(s)) = (dst.get_mut(..n), src.get(..n)) {
        d.copy_from_slice(s);
    }
}

fn nx2_build_device_properties(requested_name: &[u8]) -> Vec<u8> {
    let mut block = vec![0u8; NX2_AUDIO_PROPERTY_BLOCK_SIZE];
    let name_len = requested_name
        .len()
        .min(AUDIO_DEVICE_NAME_SIZE.saturating_sub(1));
    if let (Some(d), Some(s)) = (block.get_mut(..name_len), requested_name.get(..name_len)) {
        d.copy_from_slice(s);
    }
    let put32 = |buf: &mut [u8], off: usize, v: u32| {
        if let Some(d) = buf.get_mut(off..off.saturating_add(4)) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    };
    put32(&mut block, 0x100, 3);
    put32(&mut block, 0x104, 2);
    put32(&mut block, 0x108, AUDIO_OUT_DEFAULT_CHANNELS);
    put32(&mut block, 0x10C, AUDIO_OUT_DEFAULT_SAMPLE_RATE);
    if let Some(phys) = block.get_mut(0x110..0x210) {
        nx2_copy_device_name(phys, ACTIVE_AUDIO_DEVICE_NAME);
    }
    if let Some(lat) = block.get_mut(0x218..0x220) {
        lat.copy_from_slice(&10_000_000_u64.to_le_bytes());
    }
    put32(&mut block, 0x220, 1);
    block
}

fn nx2_set_streams_engaged(
    state: &Arc<Mutex<AudioState>>,
    ctx: &mut IpcContext<'_>,
    ids: &[u32],
    engaged: bool,
) {
    let mut events_to_signal = Vec::new();
    if let Ok(mut guard) = state.lock() {
        for &id in ids {
            if let Some(stream) = guard.nx2_sysmix_streams.get_mut(&id) {
                stream.engaged = engaged;
                if let Some(ev) = stream.state_event {
                    events_to_signal.push(ev);
                }
            }
        }
    }
    for ev in events_to_signal {
        let _ = ctx.signal_event(ev);
    }
}

fn read_nx2_in_buffer<'a>(req: &'a IpcRequest<'_>, idx: usize) -> &'a [u8] {
    req.buffers_a
        .get(idx)
        .or_else(|| req.buffers_x.get(idx))
        .map_or(&[], Vec::as_slice)
}

fn push_nx2_out_buffer(req: &IpcRequest<'_>, resp: &mut IpcResponse, data: Vec<u8>) {
    if let Some(&cap) = req.buffer_b_lens.first() {
        let mut trimmed = data;
        trimmed.truncate(cap);
        resp.out_buffers_b.push((0, trimmed));
    } else if let Some(&cap) = req.buffer_c_lens.first() {
        let mut trimmed = data;
        trimmed.truncate(cap);
        resp.out_buffers_c.push((0, trimmed));
    }
}

fn nx2_out_buffer_cap(req: &IpcRequest<'_>) -> usize {
    req.buffer_b_lens
        .first()
        .or_else(|| req.buffer_c_lens.first())
        .copied()
        .unwrap_or(0)
}

/// Horizon OS Switch 2 `auddmg:u` (`auddmg:u::INx2AudioDeviceManagerService`) root service.
#[derive(Debug, viberden_state::SaveState)]
pub struct Nx2AudioDeviceManagerService {
    state: Arc<Mutex<AudioState>>,
}

impl Nx2AudioDeviceManagerService {
    /// Creates an `auddmg:u` service sharing `state` with `audsmx:u`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for Nx2AudioDeviceManagerService {
    crate::ipc::saved_service!(Nx2AudioDeviceManagerService);

    fn service_name(&self) -> &'static str {
        "auddmg:u"
    }

    fn interface_name(&self) -> &'static str {
        "auddmg:u::INx2AudioDeviceManagerService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NX2_AUDDMG_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    Nx2AudioVirtualDeviceManager::new(Arc::clone(&self.state)),
                ))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS Switch 2 `auddmg:u::INx2AudioVirtualDeviceManager` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct Nx2AudioVirtualDeviceManager {
    state: Arc<Mutex<AudioState>>,
    state_event: Option<KernelObjectHandle>,
}

impl Nx2AudioVirtualDeviceManager {
    const fn new(state: Arc<Mutex<AudioState>>) -> Self {
        Self {
            state,
            state_event: None,
        }
    }
}

impl ServiceHandler for Nx2AudioVirtualDeviceManager {
    crate::ipc::saved_service!(Nx2AudioVirtualDeviceManager);

    fn service_name(&self) -> &'static str {
        "auddmg:u"
    }

    fn interface_name(&self) -> &'static str {
        "auddmg:u::INx2AudioVirtualDeviceManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NX2_AUDDMG_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let count = u32::from(nx2_out_buffer_cap(req) >= AUDIO_DEVICE_NAME_SIZE);
                let mut resp = IpcResponse::ok_raw(count.to_le_bytes().to_vec());
                if count != 0 {
                    let mut buf = vec![0u8; AUDIO_DEVICE_NAME_SIZE];
                    nx2_copy_device_name(&mut buf, NX2_VIRTUAL_DEVICE_NAME);
                    push_nx2_out_buffer(req, &mut resp, buf);
                }
                resp
            }
            100 => {
                let mut buf = vec![0u8; AUDIO_DEVICE_NAME_SIZE];
                nx2_copy_device_name(&mut buf, NX2_VIRTUAL_DEVICE_NAME);
                let mut resp = IpcResponse::ok();
                push_nx2_out_buffer(req, &mut resp, buf);
                resp
            }
            300 => IpcResponse::ok(),
            401 => {
                let name = read_nx2_in_buffer(req, 0);
                let block = nx2_build_device_properties(name);
                let mut resp = IpcResponse::ok();
                push_nx2_out_buffer(req, &mut resp, block);
                resp
            }
            500 => AudioDevice::ensure_event(&mut self.state_event, ctx, false),
            700 => {
                let Ok(stream_id) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                nx2_set_streams_engaged(&self.state, ctx, &[stream_id], true);
                IpcResponse::ok()
            }
            800 => {
                let Ok(stream_id) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                nx2_set_streams_engaged(&self.state, ctx, &[stream_id], false);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.state_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

/// Horizon OS Switch 2 `audsmx:u` (`audsmx:u::INx2AudioSoundMixerService`) root service.
#[derive(Debug, viberden_state::SaveState)]
pub struct Nx2AudioSoundMixerService {
    state: Arc<Mutex<AudioState>>,
}

impl Nx2AudioSoundMixerService {
    /// Creates an `audsmx:u` service sharing `state` with `auddmg:u`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for Nx2AudioSoundMixerService {
    crate::ipc::saved_service!(Nx2AudioSoundMixerService);

    fn service_name(&self) -> &'static str {
        "audsmx:u"
    }

    fn interface_name(&self) -> &'static str {
        "audsmx:u::INx2AudioSoundMixerService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NX2_AUDSMX_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(Nx2SysmixUserSession::new(
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Static command table for Switch 2 `aud:u` (`aud:u::INativeAudioManager`).
pub const NX2_AUD_U_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetAudioInManager",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAudioOutManager",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetAudioRendererManager",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Switch 2 unified native audio manager (`aud:u`) returning `IAudioInManager`,
/// `IAudioOutManager`, and `IAudioRendererManager` over the shared [`AudioState`].
#[derive(Debug, viberden_state::SaveState)]
pub struct NativeAudioManager {
    state: Arc<Mutex<AudioState>>,
}

impl NativeAudioManager {
    /// Creates an `aud:u` manager backed by `state`.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for NativeAudioManager {
    crate::ipc::saved_service!(NativeAudioManager);

    fn service_name(&self) -> &'static str {
        "aud:u"
    }

    fn interface_name(&self) -> &'static str {
        "aud:u::INativeAudioManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NX2_AUD_U_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let iface: Box<dyn ServiceHandler> = match req.cmd_id {
            0 => Box::new(AudioInManager::with_state(Arc::clone(&self.state))),
            1 => Box::new(AudioOutManager::with_state(Arc::clone(&self.state))),
            2 => Box::new(AudioRendererManager::with_state(Arc::clone(&self.state))),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(iface)],
            always_move_handles: false,
        }
    }
}

/// Horizon OS Switch 2 `audsmx:u::INx2SysmixUserSession` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct Nx2SysmixUserSession {
    state: Arc<Mutex<AudioState>>,
}

impl Nx2SysmixUserSession {
    const fn new(state: Arc<Mutex<AudioState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for Nx2SysmixUserSession {
    crate::ipc::saved_service!(Nx2SysmixUserSession);

    fn service_name(&self) -> &'static str {
        "audsmx:u"
    }

    fn interface_name(&self) -> &'static str {
        "audsmx:u::INx2SysmixUserSession"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NX2_AUDSMX_SESSION_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                // CreateStream(u32 kind, u32 flags, u64 pid, u64 buffer, u64 size)
                let (Ok(_kind), Ok(_flags), Ok(_pid), Ok(buffer), Ok(size)) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_u64_le(req.raw_in, 8),
                    read_u64_le(req.raw_in, 16),
                    read_u64_le(req.raw_in, 24),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !nx2_sysmix_buffer_usable(buffer, size)
                    || !ctx.is_range_mapped(GuestVAddr::new(buffer), size)
                {
                    return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                }
                let Ok(state_ev) = ctx.create_owned_event(false) else {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                };
                let Ok(data_ev) = ctx.create_owned_event(false) else {
                    let _ = ctx.release_service_ref(state_ev);
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    let _ = ctx.release_service_ref(state_ev);
                    let _ = ctx.release_service_ref(data_ev);
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let stream_id = guard.nx2_sysmix_next_id;
                let next = stream_id.wrapping_add(1);
                guard.nx2_sysmix_next_id = if next == 0 { 1 } else { next };
                guard.nx2_sysmix_streams.insert(
                    stream_id,
                    Nx2SysmixStream {
                        buffer,
                        size,
                        sample_type: 0,
                        channels: 0,
                        sample_rate: 0,
                        frames: 0,
                        data_offset: NX2_SYSMIX_DATA_OFFSET,
                        open: false,
                        engaged: false,
                        data_mode: 0,
                        data_threshold: 0,
                        gain: 1.0,
                        state_event: Some(state_ev),
                        data_event: Some(data_ev),
                    },
                );
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: stream_id.to_le_bytes().to_vec(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(Nx2SysmixStreamSession {
                        state: Arc::clone(&self.state),
                        stream_id,
                    }))],
                    always_move_handles: false,
                }
            }
            2 | 3 => {
                let raw = read_nx2_in_buffer(req, 0);
                let (chunks, _) = raw.as_chunks::<4>();
                let ids: Vec<u32> = chunks.iter().map(|c| u32::from_le_bytes(*c)).collect();
                nx2_set_streams_engaged(&self.state, ctx, &ids, req.cmd_id == 2);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS Switch 2 `audsmx:u::INx2SysmixStreamSession` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct Nx2SysmixStreamSession {
    state: Arc<Mutex<AudioState>>,
    stream_id: u32,
}

impl ServiceHandler for Nx2SysmixStreamSession {
    crate::ipc::saved_service!(Nx2SysmixStreamSession);

    fn service_name(&self) -> &'static str {
        "audsmx:u"
    }

    fn interface_name(&self) -> &'static str {
        "audsmx:u::INx2SysmixStreamSession"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NX2_AUDSMX_STREAM_COMMANDS
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches the cohesive Switch 2 audsmx:u stream session command table"
    )]
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let (
                    Ok(sample_type),
                    Ok(channels),
                    Ok(sample_rate),
                    Ok(frames),
                    Ok(_prefill),
                    Ok(flags),
                ) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_u32_le(req.raw_in, 8),
                    read_u32_le(req.raw_in, 12),
                    read_u32_le(req.raw_in, 16),
                    read_u32_le(req.raw_in, 20),
                )
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let data_offset = NX2_SYSMIX_DATA_OFFSET.saturating_add(if (flags & 1) != 0 {
                    NX2_SYSMIX_DATA_OFFSET_EXTENDED
                } else {
                    0
                });
                let state_ev = {
                    let Ok(mut guard) = self.state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    let Some(stream) = guard.nx2_sysmix_streams.get_mut(&self.stream_id) else {
                        return IpcResponse::err(AUDIO_RESULT_NOT_FOUND);
                    };
                    if !nx2_sysmix_open_valid(
                        sample_type,
                        channels,
                        frames,
                        data_offset,
                        stream.size,
                    ) {
                        return IpcResponse::err(AUDIO_RESULT_INVALID_ARGUMENT);
                    }
                    stream.sample_type = sample_type;
                    stream.channels = channels;
                    stream.sample_rate = sample_rate;
                    stream.frames = frames;
                    stream.data_offset = data_offset;
                    stream.open = true;
                    stream.state_event
                };
                if let Some(ev) = state_ev {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse::ok()
            }
            1 => {
                let state_ev = {
                    let Ok(mut guard) = self.state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    let Some(stream) = guard.nx2_sysmix_streams.get_mut(&self.stream_id) else {
                        return IpcResponse::err(AUDIO_RESULT_NOT_FOUND);
                    };
                    stream.open = false;
                    stream.state_event
                };
                if let Some(ev) = state_ev {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse::ok()
            }
            2 => {
                let state_val = self.state.lock().ok().map_or(0u32, |g| {
                    g.nx2_sysmix_streams.get(&self.stream_id).map_or(0, |s| {
                        if !s.open {
                            0
                        } else if s.engaged {
                            2
                        } else {
                            1
                        }
                    })
                });
                IpcResponse::ok_raw(state_val.to_le_bytes().to_vec())
            }
            3 => {
                let gain = self.state.lock().ok().map_or(1.0_f32, |g| {
                    g.nx2_sysmix_streams
                        .get(&self.stream_id)
                        .map_or(1.0_f32, |s| s.gain)
                });
                IpcResponse::ok_raw(gain.to_bits().to_le_bytes().to_vec())
            }
            4 => {
                let Ok(bits) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let gain = f32::from_bits(bits);
                let clamped = if gain.is_finite() {
                    gain.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if let Ok(mut guard) = self.state.lock()
                    && let Some(stream) = guard.nx2_sysmix_streams.get_mut(&self.stream_id)
                {
                    stream.gain = clamped;
                }
                IpcResponse::ok()
            }
            5 => {
                let ev = self.state.lock().ok().and_then(|g| {
                    g.nx2_sysmix_streams
                        .get(&self.stream_id)
                        .and_then(|s| s.state_event)
                });
                match ev {
                    Some(h) => IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: Vec::new(),
                        out_objects: vec![OutObject::CopyHandle(h)],
                        always_move_handles: false,
                    },
                    None => IpcResponse::err(AUDIO_RESULT_NOT_FOUND),
                }
            }
            6 | 8 | 9 | 12 => IpcResponse::ok(),
            7 => {
                let (Ok(mode), Ok(threshold)) =
                    (read_u32_le(req.raw_in, 0), read_i32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let (ev_opt, should_signal) = {
                    let Ok(mut guard) = self.state.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    let Some(stream) = guard.nx2_sysmix_streams.get_mut(&self.stream_id) else {
                        return IpcResponse::err(AUDIO_RESULT_NOT_FOUND);
                    };
                    stream.data_mode = mode;
                    stream.data_threshold = threshold;
                    let sig = mode != 0
                        && stream.open
                        && i64::from(stream.frames) >= i64::from(threshold);
                    (stream.data_event, sig)
                };
                let Some(ev) = ev_opt else {
                    return IpcResponse::err(AUDIO_RESULT_NOT_FOUND);
                };
                if should_signal {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopyHandle(ev)],
                    always_move_handles: false,
                }
            }
            10 | 11 => {
                let Ok(frames) = read_i32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let echoed = u32::try_from(frames.max(0)).unwrap_or(0);
                IpcResponse::ok_raw(echoed.to_le_bytes().to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        let removed = self
            .state
            .lock()
            .ok()
            .and_then(|mut g| g.nx2_sysmix_streams.remove(&self.stream_id));
        if let Some(stream) = removed {
            if let Some(ev) = stream.state_event {
                let _ = ctx.release_service_ref(ev);
            }
            if let Some(ev) = stream.data_event {
                let _ = ctx.release_service_ref(ev);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX};
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::kernel_objects::KObject;
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, BUF_C0_VA, BUF_X0_VA, DecodedCmifResp, MockGuestMem, build_cmif_req,
        make_kernel, open_direct_session, resolve_move_session, send_cmif,
    };
    use crate::svc::SvcRequest;

    #[derive(Debug, Default)]
    struct RecordingPcmSink {
        total_samples: AtomicU64,
        calls: AtomicU64,
    }

    impl AudioPcmSink for RecordingPcmSink {
        fn submit_pcm_metadata(
            &self,
            sample_rate: u32,
            channel_count: u32,
            volume: f32,
            sample_count: u64,
        ) {
            assert_eq!(sample_rate, AUDIO_OUT_DEFAULT_SAMPLE_RATE);
            assert!(channel_count == 1 || channel_count == 2 || channel_count == 6);
            assert!(volume >= 0.0);
            self.total_samples
                .fetch_add(sample_count, Ordering::Relaxed);
            self.calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct Env {
        kernel: crate::svc::KernelState,
        caller: KernelObjectHandle,
        router: IpcRouter,
        mem: MockGuestMem,
        state: Arc<Mutex<AudioState>>,
    }

    impl Env {
        fn new() -> Self {
            let (kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
            let mut router = IpcRouter::new().unwrap();
            let state = Arc::new(Mutex::new(AudioState::new()));
            let s1 = Arc::clone(&state);
            router
                .registry_mut()
                .register("audout:u", move || {
                    Box::new(AudioOutManager::with_state(Arc::clone(&s1)))
                })
                .unwrap();
            let s2 = Arc::clone(&state);
            router
                .registry_mut()
                .register("audren:u", move || {
                    Box::new(AudioRendererManager::with_state(Arc::clone(&s2)))
                })
                .unwrap();
            let s3 = Arc::clone(&state);
            router
                .registry_mut()
                .register("audctl", move || {
                    Box::new(AudioControllerService::with_state(Arc::clone(&s3)))
                })
                .unwrap();
            Self {
                kernel,
                caller,
                router,
                mem: MockGuestMem::new(),
                state,
            }
        }

        fn open(&mut self, svc: &str) -> KernelObjectHandle {
            open_direct_session(&mut self.kernel, &mut self.router, svc).1
        }

        fn call(&mut self, sess: KernelObjectHandle, cmd: u32, raw: &[u8]) -> DecodedCmifResp {
            let frame = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                sess,
                &mut self.mem,
                &frame,
            )
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "test helper mirrors CMIF X/A/B/C buffer descriptors"
        )]
        fn call_bufs(
            &mut self,
            sess: KernelObjectHandle,
            cmd: u32,
            raw: &[u8],
            x: &[BufferDescriptorX],
            a: &[BufferDescriptorABW],
            b: &[BufferDescriptorABW],
            c: &[BufferDescriptorC],
        ) -> DecodedCmifResp {
            let frame = build_cmif_req(false, &[], x, a, b, c, cmd, raw);
            send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                sess,
                &mut self.mem,
                &frame,
            )
        }

        fn u32_of(resp: &DecodedCmifResp) -> u32 {
            u32::from_le_bytes(resp.raw_out[..4].try_into().unwrap())
        }

        fn i32_of(resp: &DecodedCmifResp) -> i32 {
            i32::from_le_bytes(resp.raw_out[..4].try_into().unwrap())
        }

        fn f32_of(resp: &DecodedCmifResp) -> f32 {
            f32::from_le_bytes(resp.raw_out[..4].try_into().unwrap())
        }

        fn u64_of(resp: &DecodedCmifResp) -> u64 {
            u64::from_le_bytes(resp.raw_out[..8].try_into().unwrap())
        }
    }

    fn make_params(execution_mode: u8, revision: u32, perf_frames: u32) -> Vec<u8> {
        let mut raw = vec![0u8; AUDIO_RENDERER_PARAM_SIZE];
        raw[0x00..0x04].copy_from_slice(&48_000_u32.to_le_bytes());
        raw[0x04..0x08].copy_from_slice(&240_u32.to_le_bytes());
        raw[0x08..0x0C].copy_from_slice(&24_u32.to_le_bytes());
        raw[0x0C..0x10].copy_from_slice(&2_u32.to_le_bytes());
        raw[0x10..0x14].copy_from_slice(&32_u32.to_le_bytes());
        raw[0x14..0x18].copy_from_slice(&1_u32.to_le_bytes());
        raw[0x18..0x1C].copy_from_slice(&4_u32.to_le_bytes());
        raw[0x1C..0x20].copy_from_slice(&perf_frames.to_le_bytes());
        raw[0x23] = execution_mode;
        raw[0x24..0x28].copy_from_slice(&2_u32.to_le_bytes());
        raw[0x28..0x2C].copy_from_slice(&4_i32.to_le_bytes());
        raw[0x30..0x34].copy_from_slice(&revision.to_le_bytes());
        raw
    }

    #[test]
    fn revision_decoder_and_work_buffer_size_formula() {
        assert_eq!(decode_audio_revision(0), Some(0));
        assert_eq!(decode_audio_revision(15), Some(15));
        assert_eq!(decode_audio_revision(16), None);
        assert_eq!(decode_audio_revision(u32::from_le_bytes(*b"REV0")), Some(0));
        assert_eq!(decode_audio_revision(u32::from_le_bytes(*b"REV1")), Some(1));
        assert_eq!(
            decode_audio_revision(u32::from_le_bytes(*b"REV?")),
            Some(15)
        );
        assert_eq!(decode_audio_revision(u32::from_le_bytes(*b"REV@")), None);
        assert_eq!(
            decode_audio_revision(u32::from_le_bytes(*b"REv@")),
            Some(16)
        );
        assert_eq!(decode_audio_revision(u32::from_le_bytes(*b"REvA")), None);
        assert_eq!(decode_audio_revision(u32::from_le_bytes(*b"BAD1")), None);
        assert_eq!(decode_audio_revision(u32::from_le_bytes(*b"REV!")), None);

        let p1 =
            AudioRendererParams::parse(&make_params(0, u32::from_le_bytes(*b"REV1"), 0)).unwrap();
        let p2 =
            AudioRendererParams::parse(&make_params(0, u32::from_le_bytes(*b"REV2"), 0)).unwrap();
        let p5 =
            AudioRendererParams::parse(&make_params(0, u32::from_le_bytes(*b"REV5"), 0)).unwrap();
        let p9 =
            AudioRendererParams::parse(&make_params(0, u32::from_le_bytes(*b"REV9"), 2)).unwrap();
        let s1 = calc_work_buffer_size(&p1).unwrap();
        let s2 = calc_work_buffer_size(&p2).unwrap();
        let s5 = calc_work_buffer_size(&p5).unwrap();
        let s9 = calc_work_buffer_size(&p9).unwrap();
        assert_eq!(s1 % 0x1000, 0);
        assert!(s2 >= s1);
        assert!(s5 < s2);
        assert!(s9 > s5);

        let mut huge = p9;
        huge.sub_mixes = u32::MAX;
        huge.sinks = u32::MAX;
        huge.mixes = u32::MAX;
        huge.sample_count = u32::MAX;
        assert_eq!(
            calc_work_buffer_size(&huge),
            Err(AUDIO_RESULT_INSUFFICIENT_BUFFER)
        );
        assert_eq!(
            AudioRendererParams::parse(&[0u8; 8]),
            Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
        );
    }

    #[test]
    fn audout_manager_list_open_validation_and_session_limit() {
        let mut env = Env::new();
        let mgr = env.open("audout:u");

        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let c_name = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
        }];
        let c_small = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 16,
        }];

        // ListAudioOuts (0), ListAudioOutsAuto (2) with small/no/valid buffer.
        let r0 = env.call_bufs(mgr, 0, &[], &[], &[], &b_name, &[]);
        assert_eq!(Env::u32_of(&r0), 1);
        assert_eq!(
            decode_cstr(&env.mem.read_raw(BUF_B0_VA, AUDIO_DEVICE_NAME_SIZE)),
            "DeviceOut"
        );
        assert_eq!(
            Env::u32_of(&env.call_bufs(mgr, 2, &[], &[], &[], &[], &c_small)),
            0
        );
        assert_eq!(Env::u32_of(&env.call(mgr, 0, &[])), 0);
        let r2 = env.call_bufs(mgr, 2, &[], &[], &[], &[], &c_name);
        assert_eq!(Env::u32_of(&r2), 1);
        assert_eq!(
            decode_cstr(&env.mem.read_raw(BUF_C0_VA, AUDIO_DEVICE_NAME_SIZE)),
            "DeviceOut"
        );

        // Validation errors: invalid rate, invalid channels, insufficient out buffer, unknown cmd.
        let mut bad_rate = [0u8; 8];
        bad_rate[0..4].copy_from_slice(&44_100_u32.to_le_bytes());
        assert_eq!(
            env.call_bufs(mgr, 3, &bad_rate, &[], &[], &[], &c_name)
                .result,
            AUDIO_RESULT_INVALID_SAMPLE_RATE
        );
        let mut bad_ch = [0u8; 8];
        bad_ch[4..6].copy_from_slice(&3_u16.to_le_bytes());
        assert_eq!(
            env.call_bufs(mgr, 3, &bad_ch, &[], &[], &[], &c_name)
                .result,
            AUDIO_RESULT_INVALID_CHANNEL_COUNT
        );
        assert_eq!(
            env.call_bufs(mgr, 3, &[0u8; 8], &[], &[], &[], &c_small)
                .result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );
        assert_eq!(
            env.call(mgr, 99, &[]).result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // A name other than the default device's is not found; an empty one is the default device.
        let a_name = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        for (name, result) in [
            ("DeviceOu", AUDIO_RESULT_NOT_FOUND),
            ("DeviceOut", AUDIO_RESULT_INSUFFICIENT_BUFFER),
            ("", AUDIO_RESULT_INSUFFICIENT_BUFFER),
        ] {
            env.mem.write_raw(BUF_A0_VA, &encode_device_name(name));
            let r = env.call_bufs(mgr, 1, &[0u8; 8], &[], &a_name, &[], &[]);
            assert_eq!(r.result, result, "{name:?}");
        }

        // Open up to AUDIO_OUT_MAX_SESSIONS; next fails with OUT_OF_SESSIONS.
        let mut opened = Vec::new();
        for ch in [0_u16, 1, 2, 6] {
            let mut p = [0u8; 8];
            p[4..6].copy_from_slice(&ch.to_le_bytes());
            let r = env.call_bufs(mgr, 1, &p, &[], &[], &b_name, &[]);
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(
                u32::from_le_bytes(r.raw_out[0..4].try_into().unwrap()),
                48_000
            );
            assert_eq!(
                u32::from_le_bytes(r.raw_out[4..8].try_into().unwrap()),
                if ch == 0 { 2 } else { u32::from(ch) }
            );
            assert_eq!(
                u32::from_le_bytes(r.raw_out[8..12].try_into().unwrap()),
                AUDIO_SAMPLE_FORMAT_PCM_INT16
            );
            assert_eq!(
                u32::from_le_bytes(r.raw_out[12..16].try_into().unwrap()),
                AUDIO_OUT_STATE_STOPPED
            );
            opened.push(r.move_handles[0]);
        }
        assert_eq!(
            env.state.lock().unwrap().audout_open_sessions(),
            AUDIO_OUT_MAX_SESSIONS
        );
        assert_eq!(
            env.call_bufs(mgr, 1, &[0u8; 8], &[], &[], &b_name, &[])
                .result,
            AUDIO_RESULT_OUT_OF_SESSIONS
        );
    }

    #[test]
    fn audout_queue_release_flush_volume_and_pcm_sink() {
        let mut env = Env::new();
        let sink = Arc::new(RecordingPcmSink::default());
        env.state
            .lock()
            .unwrap()
            .set_pcm_sink(Arc::clone(&sink) as Arc<dyn AudioPcmSink>);
        let mgr = env.open("audout:u");
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let open_r = env.call_bufs(mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out = resolve_move_session(&env.kernel, open_r.move_handles[0]);

        // RegisterBufferEvent (4) idempotently returns an event handle.
        assert_eq!(env.call(out, 4, &[]).copy_handles.len(), 1);
        assert_eq!(env.call(out, 4, &[]).copy_handles.len(), 1);

        // AppendAudioOutBuffer (3) while Stopped + Contains (6) + Count (9).
        let mut desc = [0u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        desc[0x18..0x20].copy_from_slice(&4096_u64.to_le_bytes()); // 1024 stereo i16 samples
        env.mem.write_raw(BUF_A0_VA, &desc);
        let a_buf = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            flags: 0,
        }];
        let tag1 = 0x1111_2222_3333_4444_u64;
        assert_eq!(
            env.call_bufs(out, 3, &tag1.to_le_bytes(), &[], &a_buf, &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.call(out, 6, &tag1.to_le_bytes()).raw_out[0], 1);
        assert_eq!(env.call(out, 6, &0xDEAD_u64.to_le_bytes()).raw_out[0], 0);
        assert_eq!(Env::u32_of(&env.call(out, 9, &[])), 1);

        // Start (1) drains queued -> released, updates played_samples and PCM sink; 2nd Start fails.
        assert_eq!(env.call(out, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&env.call(out, 0, &[])), AUDIO_OUT_STATE_STARTED);
        assert_eq!(env.call(out, 1, &[]).result, AUDIO_RESULT_OPERATION_FAILED);
        assert_eq!(sink.total_samples.load(Ordering::Relaxed), 1024);
        assert_eq!(Env::u64_of(&env.call(out, 10, &[])), 1024);
        // GetAudioOutBufferCount (9) excludes released buffers; Contains (6) still finds tag1.
        assert_eq!(Env::u32_of(&env.call(out, 9, &[])), 0);
        assert_eq!(env.call(out, 6, &tag1.to_le_bytes()).raw_out[0], 1);

        // GetReleasedAudioOutBuffers (5) pops tag1.
        let b_rel = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 64,
            flags: 0,
        }];
        let rel = env.call_bufs(out, 5, &[], &[], &[], &b_rel, &[]);
        assert_eq!(Env::u32_of(&rel), 1);
        assert_eq!(
            u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
            tag1
        );

        // Stop (2), AppendAudioOutBufferAuto (7), Flush (11) while Stopped preserves queue.
        assert_eq!(env.call(out, 2, &[]).result, ResultCode::SUCCESS);
        env.mem.write_raw(BUF_X0_VA, &desc);
        let x_buf = [BufferDescriptorX {
            address: BUF_X0_VA,
            size: u16::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            counter: 0,
        }];
        let tag2 = 0x5555_6666_7777_8888_u64;
        assert_eq!(
            env.call_bufs(out, 7, &tag2.to_le_bytes(), &x_buf, &[], &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        let c_rel = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 64,
        }];
        assert_eq!(env.call(out, 11, &[]).raw_out[0], 0);
        assert_eq!(Env::u32_of(&env.call(out, 9, &[])), 1);
        assert_eq!(
            Env::u32_of(&env.call_bufs(out, 8, &[], &[], &[], &[], &c_rel)),
            0
        );
        // Start (1) drains tag2 -> released; Flush (11) returns true while Started; GetReleasedAuto pops tag2.
        assert_eq!(env.call(out, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&env.call(out, 9, &[])), 0);
        assert_eq!(env.call(out, 11, &[]).raw_out[0], 1);
        let rel2 = env.call_bufs(out, 8, &[], &[], &[], &[], &c_rel);
        assert_eq!(Env::u32_of(&rel2), 1);
        assert_eq!(
            u64::from_le_bytes(env.mem.read_raw(BUF_C0_VA, 8).try_into().unwrap()),
            tag2
        );

        // 32-buffer cap counts queued + released while GetAudioOutBufferCount counts queued only.
        assert_eq!(
            env.call_bufs(out, 3, &0xAA_u64.to_le_bytes(), &[], &a_buf, &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.call(out, 2, &[]).result, ResultCode::SUCCESS);
        for i in 0..(AUDIO_OUT_MAX_BUFFERS - 1) {
            let t = u64::try_from(i).unwrap();
            assert_eq!(
                env.call_bufs(out, 3, &t.to_le_bytes(), &[], &a_buf, &[], &[])
                    .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            Env::u32_of(&env.call(out, 9, &[])),
            u32::try_from(AUDIO_OUT_MAX_BUFFERS - 1).unwrap()
        );
        assert_eq!(
            env.call_bufs(out, 3, &99_u64.to_le_bytes(), &[], &a_buf, &[], &[])
                .result,
            AUDIO_RESULT_BUFFER_COUNT_REACHED
        );
        assert_eq!(
            env.call(out, 12, &(-0.5_f32).to_le_bytes()).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call(out, 12, &f32::NAN.to_le_bytes()).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call(out, 12, &0.75_f32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert!((Env::f32_of(&env.call(out, 13, &[])) - 0.75).abs() < f32::EPSILON);
        assert_eq!(
            env.call(out, 99, &[]).result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }

    #[test]
    fn audren_manager_and_renderer_lifecycle() {
        let mut env = Env::new();
        let mgr = env.open("audren:u");
        let rev = u32::from_le_bytes(*b"REV8");
        let params = make_params(0, rev, 0);

        // GetWorkBufferSize (1) + invalid revision rejection.
        let sz = Env::u64_of(&env.call(mgr, 1, &params));
        assert!(sz >= 0x1000 && sz.is_multiple_of(0x1000));
        let bad_params = make_params(0, u32::from_le_bytes(*b"BAD0"), 0);
        assert_eq!(
            env.call(mgr, 1, &bad_params).result,
            AUDIO_RESULT_INVALID_REVISION
        );

        // OpenAudioRenderer (0) rejects undersized tmem, accepts valid size.
        let mut open_small = params.clone();
        open_small.resize(0x40, 0);
        open_small[0x38..0x40].copy_from_slice(&0x100_u64.to_le_bytes());
        assert_eq!(
            env.call(mgr, 0, &open_small).result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );

        let mut open_ok = params;
        open_ok.resize(0x40, 0);
        open_ok[0x38..0x40].copy_from_slice(&sz.to_le_bytes());
        let ren_r = env.call(mgr, 0, &open_ok);
        assert_eq!(ren_r.result, ResultCode::SUCCESS);
        let ren = resolve_move_session(&env.kernel, ren_r.move_handles[0]);

        // SampleRate (0), SampleCount (1), MixBufferCount (2), State (3), Start (5), Stop (6).
        assert_eq!(Env::u32_of(&env.call(ren, 0, &[])), 48_000);
        assert_eq!(Env::u32_of(&env.call(ren, 1, &[])), 240);
        assert_eq!(Env::u32_of(&env.call(ren, 2, &[])), 24);
        assert_eq!(Env::u32_of(&env.call(ren, 3, &[])), 1);
        assert_eq!(env.call(ren, 5, &[]).result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&env.call(ren, 3, &[])), 0);
        assert_eq!(env.call(ren, 7, &[]).copy_handles.len(), 1);
        assert_eq!(env.call(ren, 6, &[]).result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&env.call(ren, 3, &[])), 1);

        // RequestUpdate (4) + RequestUpdateAuto (10) + invalid input rejection.
        let mut upd = [0u8; AUDIO_UPDATE_DATA_HEADER_SIZE];
        upd[0..4].copy_from_slice(&rev.to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &upd);
        env.mem.write_raw(BUF_X0_VA, &upd);
        let a_u = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 0x40,
            flags: 0,
        }];
        let b_u = [
            BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 0x40,
                flags: 0,
            },
            BufferDescriptorABW {
                address: BUF_B0_VA + 0x100,
                size: 0x40,
                flags: 0,
            },
        ];
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_u, &b_u, &[]).result,
            ResultCode::SUCCESS
        );
        let hdr = env.mem.read_raw(BUF_B0_VA, 0x40);
        assert_eq!(u32::from_le_bytes(hdr[0..4].try_into().unwrap()), rev);
        assert_eq!(
            u32::from_le_bytes(hdr[0x3C..0x40].try_into().unwrap()),
            0x40
        );

        let x_u = [BufferDescriptorX {
            address: BUF_X0_VA,
            size: 0x40,
            counter: 0,
        }];
        let c_u = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0x40,
        }];
        assert_eq!(
            env.call_bufs(ren, 10, &[], &x_u, &[], &[], &c_u).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.call(ren, 4, &[]).result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );

        // RenderingTimeLimit (8/9), Execute (11), VoiceDropParameter (12/13), Manual mode (3).
        assert_eq!(
            env.call(ren, 8, &0_u32.to_le_bytes()).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call(ren, 8, &101_u32.to_le_bytes()).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call(ren, 8, &75_u32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(Env::u32_of(&env.call(ren, 9, &[])), 75);
        assert_eq!(env.call(ren, 11, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call(ren, 12, &f32::NAN.to_le_bytes()).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call(ren, 12, &0.5_f32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert!((Env::f32_of(&env.call(ren, 13, &[])) - 0.5).abs() < f32::EPSILON);

        let manual = make_params(1, rev, 0);
        let m_r = env.call(mgr, 3, &manual);
        assert_eq!(m_r.result, ResultCode::SUCCESS);
        let m_ren = resolve_move_session(&env.kernel, m_r.move_handles[0]);
        assert_eq!(env.call(m_ren, 7, &[]).result, AUDIO_RESULT_NOT_SUPPORTED);
        // 3rd session exceeds AUDIO_RENDERER_MAX_SESSIONS.
        assert_eq!(
            env.call(mgr, 3, &manual).result,
            AUDIO_RESULT_OUT_OF_SESSIONS
        );
        assert_eq!(
            env.call(mgr, 99, &[]).result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        assert_eq!(
            env.call(ren, 99, &[]).result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }

    #[test]
    fn audren_audio_device_and_audctl_roundtrip() {
        let mut env = Env::new();
        let mgr = env.open("audren:u");
        let rev = u32::from_le_bytes(*b"REV8");

        // GetAudioDeviceService (2) + GetAudioDeviceServiceWithRevisionInfo (4).
        assert_eq!(env.call(mgr, 2, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call(mgr, 4, &u32::from_le_bytes(*b"BAD0").to_le_bytes())
                .result,
            AUDIO_RESULT_INVALID_REVISION
        );
        let dev_r = env.call(mgr, 4, &rev.to_le_bytes());
        assert_eq!(dev_r.result, ResultCode::SUCCESS);
        let dev = resolve_move_session(&env.kernel, dev_r.move_handles[0]);

        // ListAudioDeviceName (0) & Auto (6).
        let b_devs = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE * 4).unwrap(),
            flags: 0,
        }];
        assert_eq!(
            Env::i32_of(&env.call_bufs(dev, 0, &[], &[], &[], &b_devs, &[])),
            3
        );
        assert_eq!(
            decode_cstr(&env.mem.read_raw(BUF_B0_VA, AUDIO_DEVICE_NAME_SIZE)),
            "AudioStereoJackOutput"
        );
        let c_dev = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
        }];
        assert_eq!(
            Env::i32_of(&env.call_bufs(dev, 6, &[], &[], &[], &[], &c_dev)),
            1
        );

        // Set/Get volume (1/2 and Auto 7/8) + GetActiveAudioDeviceName (3/10) + events (4/11) + channels (5).
        env.mem
            .write_raw(BUF_A0_VA, &encode_device_name("AudioTvOutput"));
        env.mem
            .write_raw(BUF_X0_VA, &encode_device_name("AudioTvOutput"));
        let a_n = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let x_n = [BufferDescriptorX {
            address: BUF_X0_VA,
            size: u16::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            counter: 0,
        }];
        assert_eq!(
            env.call_bufs(dev, 1, &0.25_f32.to_le_bytes(), &[], &a_n, &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        assert!(
            (Env::f32_of(&env.call_bufs(dev, 2, &[], &[], &a_n, &[], &[])) - 0.25).abs()
                < f32::EPSILON
        );
        assert_eq!(
            env.call_bufs(dev, 7, &0.5_f32.to_le_bytes(), &x_n, &[], &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        assert!(
            (Env::f32_of(&env.call_bufs(dev, 8, &[], &x_n, &[], &[], &[])) - 0.5).abs()
                < f32::EPSILON
        );
        assert_eq!(
            env.call_bufs(dev, 1, &(-1.0_f32).to_le_bytes(), &[], &a_n, &[], &[])
                .result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call_bufs(dev, 3, &[], &[], &[], &b_devs, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            decode_cstr(&env.mem.read_raw(BUF_B0_VA, AUDIO_DEVICE_NAME_SIZE)),
            "AudioTvOutput"
        );
        assert_eq!(
            env.call_bufs(dev, 10, &[], &[], &[], &[], &c_dev).result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.call(dev, 4, &[]).copy_handles.len(), 1);
        assert_eq!(Env::u32_of(&env.call(dev, 5, &[])), 2);
        assert_eq!(env.call(dev, 11, &[]).copy_handles.len(), 1);
        assert_eq!(
            env.call(dev, 99, &[]).result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );

        // audctl (0, 1, 2, 3, 4, 9, 10, 32) across all 6 targets (0..6) with Speaker (2) default.
        let ctl = env.open("audctl");
        assert_eq!(Env::i32_of(&env.call(ctl, 2, &[])), 0);
        assert_eq!(Env::i32_of(&env.call(ctl, 3, &[])), 15);
        let tgt_r = env.call(ctl, 32, &[]);
        assert_eq!(tgt_r.result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&tgt_r), 2);
        for target in 0_u32..6 {
            let t_bytes = target.to_le_bytes();
            assert_eq!(Env::i32_of(&env.call(ctl, 0, &t_bytes)), 15);
            assert_eq!(env.call(ctl, 4, &t_bytes).raw_out[0], 0);
            assert_eq!(Env::u32_of(&env.call(ctl, 9, &t_bytes)), 1);
            let mut sm = [0u8; 8];
            sm[0..4].copy_from_slice(&t_bytes);
            sm[4..8].copy_from_slice(&(target % 4).to_le_bytes());
            assert_eq!(env.call(ctl, 10, &sm).result, ResultCode::SUCCESS);
            assert_eq!(Env::u32_of(&env.call(ctl, 9, &t_bytes)), target % 4);
        }

        let mut sv = [0u8; 8];
        sv[0..4].copy_from_slice(&5_u32.to_le_bytes());
        sv[4..8].copy_from_slice(&99_i32.to_le_bytes());
        assert_eq!(env.call(ctl, 1, &sv).result, ResultCode::SUCCESS);
        assert_eq!(Env::i32_of(&env.call(ctl, 0, &5_u32.to_le_bytes())), 15);
        sv[4..8].copy_from_slice(&(-5_i32).to_le_bytes());
        assert_eq!(env.call(ctl, 1, &sv).result, ResultCode::SUCCESS);
        assert_eq!(Env::i32_of(&env.call(ctl, 0, &5_u32.to_le_bytes())), 0);
        for cmd in [0_u32, 4, 9] {
            assert_eq!(
                env.call(ctl, cmd, &6_u32.to_le_bytes()).result,
                AUDIO_RESULT_INVALID_ARGUMENT
            );
        }
        let mut sm_bad = [0u8; 8];
        sm_bad[0..4].copy_from_slice(&6_u32.to_le_bytes());
        assert_eq!(
            env.call(ctl, 10, &sm_bad).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        sm_bad[0..4].copy_from_slice(&2_u32.to_le_bytes());
        sm_bad[4..8].copy_from_slice(&4_u32.to_le_bytes());
        assert_eq!(
            env.call(ctl, 10, &sm_bad).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        // Verify genuinely unimplemented audctl IDs (41, 99) return KERNEL_NOT_IMPLEMENTED.
        for unimpl_cmd in [41_u32, 99] {
            assert_eq!(
                env.call(ctl, unimpl_cmd, &0_u32.to_le_bytes()).result,
                ResultCode::KERNEL_NOT_IMPLEMENTED
            );
        }
    }

    #[test]
    fn audio_handler_metadata_and_on_close_cleanup() {
        let state = Arc::new(Mutex::new(AudioState::new()));
        let p = AudioRendererParams::parse(&make_params(0, REV1_MAGIC, 0)).unwrap();

        let h_out_mgr = AudioOutManager::with_state(Arc::clone(&state));
        assert_eq!(h_out_mgr.service_name(), "audout:u");
        assert_eq!(h_out_mgr.interface_name(), "audout:u::IAudioOutManager");
        assert_eq!(h_out_mgr.command_table(), AUDOUT_MANAGER_COMMANDS);

        let h_out = AudioOut::new(Arc::clone(&state), 1, 48_000, 2);
        assert_eq!(h_out.service_name(), "audout:u");
        assert_eq!(h_out.interface_name(), "audout:u::IAudioOut");
        assert_eq!(h_out.command_table(), AUDOUT_COMMANDS);

        let h_ren_mgr = AudioRendererManager::with_state(Arc::clone(&state));
        assert_eq!(h_ren_mgr.service_name(), "audren:u");
        assert_eq!(
            h_ren_mgr.interface_name(),
            "audren:u::IAudioRendererManager"
        );
        assert_eq!(h_ren_mgr.command_table(), AUDREN_MANAGER_COMMANDS);
        assert!(
            AUDREN_MANAGER_COMMANDS
                .iter()
                .any(|c| c.cmd_id == 3 && c.name == "OpenAudioRendererForManualExecution")
        );

        let h_ren = AudioRenderer::new(Arc::clone(&state), p);
        assert_eq!(h_ren.service_name(), "audren:u");
        assert_eq!(h_ren.interface_name(), "audren:u::IAudioRenderer");
        assert_eq!(h_ren.command_table(), AUDREN_COMMANDS);

        let h_dev = AudioDevice::new(Arc::clone(&state), REV1_MAGIC);
        assert_eq!(h_dev.service_name(), "audren:u");
        assert_eq!(h_dev.interface_name(), "audren:u::IAudioDevice");
        assert_eq!(h_dev.command_table(), AUDIO_DEVICE_COMMANDS);

        let h_ctl = AudioControllerService::with_state(Arc::clone(&state));
        assert_eq!(h_ctl.service_name(), "audctl");
        assert_eq!(h_ctl.interface_name(), "audctl::IAudioController");
        assert_eq!(h_ctl.command_table(), AUDCTL_COMMANDS);
        assert!(
            AUDCTL_COMMANDS
                .iter()
                .any(|c| c.cmd_id == 9 && c.name == "GetAudioOutputMode")
        );
        assert!(
            AUDCTL_COMMANDS
                .iter()
                .any(|c| c.cmd_id == 10 && c.name == "SetAudioOutputMode")
        );
        assert!(
            AUDCTL_COMMANDS
                .iter()
                .any(|c| c.cmd_id == 32 && c.name == "GetActiveOutputTarget")
        );
        assert!(AUDCTL_COMMANDS.iter().all(|c| !matches!(c.cmd_id, 41 | 99)));

        // Verify exact error module + description packing.
        assert_eq!(AUDIO_RESULT_NOT_FOUND.raw(), 153 + (1 << 9));
        assert_eq!(AUDIO_RESULT_INVALID_REVISION.raw(), 153 + (1537 << 9));

        // Verify on_close cleans up session counts and owned kernel events for all 3 sub-interfaces.
        let mut env = Env::new();
        let out_mgr = env.open("audout:u");
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let out_r = env.call_bufs(out_mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out_sess = resolve_move_session(&env.kernel, out_r.move_handles[0]);
        let ev_h = env.call(out_sess, 4, &[]).copy_handles[0];
        let ev_obj = resolve_move_session(&env.kernel, ev_h);
        assert!(matches!(
            env.kernel.objects().get(ev_obj),
            Ok(KObject::Event(ev)) if !ev.signaled
        ));
        assert_eq!(env.state.lock().unwrap().audout_open_sessions(), 1);
        env.router.reclaim_session(&mut env.kernel, out_sess);
        assert_eq!(env.state.lock().unwrap().audout_open_sessions(), 0);
        let _ = env
            .kernel
            .dispatch_svc(env.caller, SvcRequest::CloseHandle { handle: ev_h }, None);
        assert!(env.kernel.objects().get(ev_obj).is_err());

        let ren_mgr = env.open("audren:u");
        assert_eq!(env.state.lock().unwrap().audren_open_sessions(), 0);
        let mut open_zero_tmem = make_params(0, REV1_MAGIC, 0);
        open_zero_tmem.resize(0x40, 0);
        let ren_r = env.call(ren_mgr, 0, &open_zero_tmem);
        assert_eq!(ren_r.result, ResultCode::SUCCESS);
        assert_eq!(env.state.lock().unwrap().audren_open_sessions(), 1);
        let ren_sess = resolve_move_session(&env.kernel, ren_r.move_handles[0]);
        env.router.reclaim_session(&mut env.kernel, ren_sess);
        assert_eq!(env.state.lock().unwrap().audren_open_sessions(), 0);

        let dev_r = env.call(ren_mgr, 2, &[]);
        let dev_sess = resolve_move_session(&env.kernel, dev_r.move_handles[0]);
        let dev_ev_h = env.call(dev_sess, 4, &[]).copy_handles[0];
        let dev_ev_obj = resolve_move_session(&env.kernel, dev_ev_h);
        env.router.reclaim_session(&mut env.kernel, dev_sess);
        let _ = env.kernel.dispatch_svc(
            env.caller,
            SvcRequest::CloseHandle { handle: dev_ev_h },
            None,
        );
        assert!(env.kernel.objects().get(dev_ev_obj).is_err());
    }

    #[test]
    fn audio_boundary_and_mutant_killer_checks() {
        // 1. calc_work_buffer_size rev 8 vs rev 9 (with 64 effects -> +0x4000 bytes) & perf_frames 0 vs 1.
        let mut p_raw = make_params(0, u32::from_le_bytes(*b"REV8"), 0);
        p_raw[0x18..0x1C].copy_from_slice(&64_u32.to_le_bytes());
        let p8 = AudioRendererParams::parse(&p_raw).unwrap();
        let mut p9 = p8;
        p9.revision = u32::from_le_bytes(*b"REV9");
        let mut p9_perf = p9;
        p9_perf.perf_frames = 1;
        let s8 = calc_work_buffer_size(&p8).unwrap();
        let s9 = calc_work_buffer_size(&p9).unwrap();
        let s9_perf = calc_work_buffer_size(&p9_perf).unwrap();
        assert_eq!(s9.saturating_sub(s8), 0x4000);
        assert!(s9_perf > s9);

        // 2. select_out_buffer zero-length B falls through to C; zero-length C returns count 0.
        let mut env = Env::new();
        let out_mgr = env.open("audout:u");
        let b_zero = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0,
            flags: 0,
        }];
        let c_ok = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
        }];
        let c_zero = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0,
        }];
        assert_eq!(
            Env::u32_of(&env.call_bufs(out_mgr, 2, &[], &[], &[], &b_zero, &c_ok)),
            1
        );
        assert_eq!(
            Env::u32_of(&env.call_bufs(out_mgr, 2, &[], &[], &[], &b_zero, &c_zero)),
            0
        );

        // 3. AudioOut: GetAudioOutState SUCCESS, undersized/oversized append, 1-slot release cap, vol=0.0.
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let out_r = env.call_bufs(out_mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out = resolve_move_session(&env.kernel, out_r.move_handles[0]);
        let st_r = env.call(out, 0, &[]);
        assert_eq!(st_r.result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&st_r), AUDIO_OUT_STATE_STOPPED);
        assert_eq!(
            env.call(out, 12, &0.0_f32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );

        let a_small = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 16,
            flags: 0,
        }];
        let a_big = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 64,
            flags: 0,
        }];
        assert_eq!(
            env.call_bufs(out, 3, &1_u64.to_le_bytes(), &[], &a_small, &[], &[])
                .result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );
        assert_eq!(env.call(out, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call_bufs(out, 3, &1_u64.to_le_bytes(), &[], &a_big, &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.call_bufs(out, 3, &2_u64.to_le_bytes(), &[], &a_big, &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        let b_one = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 8,
            flags: 0,
        }];
        assert_eq!(
            Env::u32_of(&env.call_bufs(out, 5, &[], &[], &[], &b_one, &[])),
            1
        );
        assert_eq!(
            Env::u32_of(&env.call_bufs(out, 5, &[], &[], &[], &b_one, &[])),
            1
        );

        // 4. AudioRenderer: RequestUpdate small/large buffers & limit=100; AudioDevice per-device volumes.
    }

    #[test]
    fn audio_boundary_checks_renderer_and_device() {
        let mut env = Env::new();
        let a_small = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 16,
            flags: 0,
        }];
        let ren_mgr = env.open("audren:u");
        let ren_r = env.call(ren_mgr, 0, &make_params(0, u32::from_le_bytes(*b"REV8"), 0));
        let ren = resolve_move_session(&env.kernel, ren_r.move_handles[0]);
        assert_eq!(
            env.call(ren, 8, &100_u32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        let mut upd_big = [0u8; 128];
        upd_big[0..4].copy_from_slice(&u32::from_le_bytes(*b"REV8").to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &upd_big);
        let a_upd_big = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 128,
            flags: 0,
        }];
        let b_upd_big = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 128,
            flags: 0,
        }];
        let b_upd_small = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_small, &b_upd_big, &[])
                .result,
            AUDIO_RESULT_INVALID_UPDATE_INFO
        );
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_upd_big, &b_upd_small, &[])
                .result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_upd_big, &b_upd_big, &[])
                .result,
            ResultCode::SUCCESS
        );

        let dev_r = env.call(ren_mgr, 2, &[]);
        let dev = resolve_move_session(&env.kernel, dev_r.move_handles[0]);
        env.mem
            .write_raw(BUF_A0_VA, &encode_device_name("AudioBuiltInSpeakerOutput"));
        let a_dev_big = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 512,
            flags: 0,
        }];
        assert_eq!(
            env.call_bufs(dev, 1, &0.0_f32.to_le_bytes(), &[], &a_small, &[], &[])
                .result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );
        assert_eq!(
            env.call_bufs(dev, 2, &[], &[], &a_small, &[], &[]).result,
            AUDIO_RESULT_INSUFFICIENT_BUFFER
        );
        assert_eq!(
            env.call_bufs(dev, 1, &0.0_f32.to_le_bytes(), &[], &a_dev_big, &[], &[])
                .result,
            ResultCode::SUCCESS
        );
        assert!(
            (Env::f32_of(&env.call_bufs(dev, 2, &[], &[], &a_dev_big, &[], &[])) - 0.0).abs()
                < f32::EPSILON
        );
        env.mem
            .write_raw(BUF_A0_VA, &encode_device_name("AudioStereoJackOutput"));
        assert!(
            (Env::f32_of(&env.call_bufs(dev, 2, &[], &[], &a_dev_big, &[], &[])) - 1.0).abs()
                < f32::EPSILON
        );
        assert_eq!(AudioDevice::device_index("AudioStereoJackOutput"), Some(0));
        assert_eq!(
            AudioDevice::device_index("AudioBuiltInSpeakerOutput"),
            Some(1)
        );
        assert_eq!(AudioDevice::device_index("AudioTvOutput"), Some(2));
        assert_eq!(AudioDevice::device_index("UnknownDevice"), None);
    }

    struct FastBoundGuestMem {
        inner: MockGuestMem,
        large_writes: Vec<(u64, usize)>,
    }

    impl FastBoundGuestMem {
        fn new() -> Self {
            Self {
                inner: MockGuestMem::new(),
                large_writes: Vec::new(),
            }
        }
    }

    impl viberden_memory_model::GuestMemoryAccess for FastBoundGuestMem {
        fn read_bytes(
            &mut self,
            va: viberden_types::GuestVAddr,
            dst: &mut [u8],
        ) -> Result<(), viberden_memory_model::GuestAccessError> {
            self.inner.read_bytes(va, dst)
        }

        fn write_bytes(
            &mut self,
            va: viberden_types::GuestVAddr,
            writer: viberden_types::WriterId,
            src: &[u8],
        ) -> Result<(), viberden_memory_model::GuestAccessError> {
            if src.len() > 4096 {
                self.large_writes.push((va.get(), src.len()));
                return Ok(());
            }
            self.inner.write_bytes(va, writer, src)
        }

        fn zero_range(
            &mut self,
            va: viberden_types::GuestVAddr,
            len: viberden_types::ByteLen,
            writer: viberden_types::WriterId,
        ) -> Result<(), viberden_memory_model::GuestAccessError> {
            self.inner.zero_range(va, len, writer)
        }

        fn kernel_zero_range(
            &mut self,
            va: viberden_types::GuestVAddr,
            len: viberden_types::ByteLen,
            writer: viberden_types::WriterId,
            kind: viberden_memory_model::KernelZeroKind,
        ) -> Result<(), viberden_memory_model::GuestAccessError> {
            self.inner.kernel_zero_range(va, len, writer, kind)
        }
    }

    #[test]
    fn buffer_b_allocation_bounds_defend_against_oversized_guest_descriptors() {
        let mut env = Env::new();
        let cap_max = u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC).unwrap();
        let cap_over = cap_max + 1;
        let cap_huge = 0x8_0000_0000_u64;

        // 1. GetReleasedAudioOutBuffers clamps to self.released.len() before allocating.
        let out_mgr = env.open("audout:u");
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let out_r = env.call_bufs(out_mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out = resolve_move_session(&env.kernel, out_r.move_handles[0]);
        assert_eq!(env.call(out, 1, &[]).result, ResultCode::SUCCESS);
        let desc = [0u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        env.mem.write_raw(BUF_A0_VA, &desc);
        let a_out = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            flags: 0,
        }];
        for (tag, b_size) in [(0x1111_u64, cap_over), (0x2222_u64, cap_huge)] {
            assert_eq!(
                env.call_bufs(out, 3, &tag.to_le_bytes(), &[], &a_out, &[], &[])
                    .result,
                ResultCode::SUCCESS
            );
            let b_rel = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: b_size,
                flags: 0,
            }];
            let resp = env.call_bufs(out, 5, &[], &[], &[], &b_rel, &[]);
            assert_eq!(resp.result, ResultCode::SUCCESS);
            assert_eq!(Env::u32_of(&resp), 1);
            assert_eq!(
                u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
                tag
            );
        }
        // Empty released queue with huge B[0] still succeeds with 0 entries and no huge alloc.
        let b_huge = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: cap_huge,
            flags: 0,
        }];
        let empty_r = env.call_bufs(out, 5, &[], &[], &[], &b_huge, &[]);
        assert_eq!(empty_r.result, ResultCode::SUCCESS);
        assert_eq!(Env::u32_of(&empty_r), 0);

        // 2. RequestUpdate rejects oversized B[0] / B[1] with KERNEL_OUT_OF_MEMORY before alloc.
        let ren_mgr = env.open("audren:u");
        let rev = u32::from_le_bytes(*b"REV8");
        let ren_r = env.call(ren_mgr, 0, &make_params(0, rev, 0));
        let ren = resolve_move_session(&env.kernel, ren_r.move_handles[0]);
        let mut upd = [0u8; AUDIO_UPDATE_DATA_HEADER_SIZE];
        upd[0..4].copy_from_slice(&rev.to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &upd);
        let a_upd = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 0x40,
            flags: 0,
        }];
        let b_ok = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x40,
            flags: 0,
        };
        let bad_cases: &[&[BufferDescriptorABW]] = &[
            &[BufferDescriptorABW {
                address: BUF_B0_VA,
                size: cap_over,
                flags: 0,
            }],
            &[BufferDescriptorABW {
                address: BUF_B0_VA,
                size: cap_huge,
                flags: 0,
            }],
            &[
                b_ok,
                BufferDescriptorABW {
                    address: BUF_B0_VA + 0x100,
                    size: cap_over,
                    flags: 0,
                },
            ],
            &[
                b_ok,
                BufferDescriptorABW {
                    address: BUF_B0_VA + 0x100,
                    size: cap_huge,
                    flags: 0,
                },
            ],
            &[
                BufferDescriptorABW {
                    address: BUF_B0_VA,
                    size: cap_huge,
                    flags: 0,
                },
                BufferDescriptorABW {
                    address: BUF_B0_VA + 0x100,
                    size: cap_huge,
                    flags: 0,
                },
            ],
        ];
        for b_descs in bad_cases {
            assert_eq!(
                env.call_bufs(ren, 4, &[], &[], &a_upd, b_descs, &[]).result,
                ResultCode::KERNEL_OUT_OF_MEMORY
            );
        }

        // 3. Exact boundary B[0] == MAX_BUFFER_COPY_BYTES_PER_DESC and B[1] == MAX_BUFFER_COPY_BYTES_PER_DESC
        //    (aggregate == MAX_BUFFER_COPY_BYTES_TOTAL) succeeds cleanly.
        let mut fast_mem = FastBoundGuestMem::new();
        fast_mem.inner.write_raw(BUF_A0_VA, &upd);
        let b_exact = [
            BufferDescriptorABW {
                address: BUF_B0_VA,
                size: cap_max,
                flags: 0,
            },
            BufferDescriptorABW {
                address: BUF_B0_VA + 0x0200_0000,
                size: cap_max,
                flags: 0,
            },
        ];
        let frame = build_cmif_req(false, &[], &[], &a_upd, &b_exact, &[], 4, &[]);
        fast_mem
            .inner
            .write_raw(crate::services::test_harness::TLS_VA.get(), &frame);
        let svc_rc = env.router.execute_sync_request(
            &mut env.kernel,
            env.caller,
            crate::services::test_harness::TLS_VA,
            ren,
            &mut fast_mem,
        );
        assert_eq!(svc_rc, ResultCode::SUCCESS);
        let exact_resp = crate::services::test_harness::decode_cmif_resp(&fast_mem.inner.read_raw(
            crate::services::test_harness::TLS_VA.get(),
            crate::ipc::wire::IPC_BUFFER_SIZE,
        ));
        assert_eq!(exact_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            fast_mem.large_writes,
            vec![
                (BUF_B0_VA, MAX_BUFFER_COPY_BYTES_PER_DESC),
                (BUF_B0_VA + 0x0200_0000, MAX_BUFFER_COPY_BYTES_PER_DESC),
            ]
        );
    }

    #[test]
    fn get_released_buffers_clears_first_slot_only_when_empty_and_bounded() {
        let mut env = Env::new();
        env.router
            .registry_mut()
            .register("audin:u", {
                let st = Arc::clone(&env.state);
                move || Box::new(AudioInManager::with_state(Arc::clone(&st)))
            })
            .expect("register audin:u");
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let out_mgr = env.open("audout:u");
        let out_r = env.call_bufs(out_mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out = resolve_move_session(&env.kernel, out_r.move_handles[0]);
        let in_mgr = env.open("audin:u");
        let in_r = env.call_bufs(in_mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let audin = resolve_move_session(&env.kernel, in_r.move_handles[0]);

        let sentinel = 0xDEAD_BEEF_CAFE_BABE_u64;
        for session in [out, audin] {
            // Sub-8-byte B[0] must not touch guest memory when empty.
            env.mem.write_raw(BUF_B0_VA, &sentinel.to_le_bytes());
            let b_tiny = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 4,
                flags: 0,
            }];
            let r_tiny = env.call_bufs(session, 5, &[], &[], &[], &b_tiny, &[]);
            assert_eq!(r_tiny.result, ResultCode::SUCCESS);
            assert_eq!(Env::u32_of(&r_tiny), 0);
            assert_eq!(
                u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
                sentinel
            );

            // Exact 8-byte B[0] clears slot 0 when empty.
            let b_one = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 8,
                flags: 0,
            }];
            let r_one = env.call_bufs(session, 5, &[], &[], &[], &b_one, &[]);
            assert_eq!(r_one.result, ResultCode::SUCCESS);
            assert_eq!(Env::u32_of(&r_one), 0);
            assert_eq!(
                u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
                0
            );

            // Huge 32 GiB B[0] clears slot 0 without attempting a huge allocation.
            env.mem.write_raw(BUF_B0_VA, &sentinel.to_le_bytes());
            let b_huge = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 0x8_0000_0000,
                flags: 0,
            }];
            let r_huge = env.call_bufs(session, 5, &[], &[], &[], &b_huge, &[]);
            assert_eq!(r_huge.result, ResultCode::SUCCESS);
            assert_eq!(Env::u32_of(&r_huge), 0);
            assert_eq!(
                u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
                0
            );
        }
    }

    #[test]
    fn audout_flush_while_started_drains_queued_without_counting_played_and_signals_event() {
        let mut env = Env::new();
        let st = Arc::clone(&env.state);
        env.router
            .registry_mut()
            .register("test:out", move || {
                let mut ao = AudioOut::new(Arc::clone(&st), 1, 48_000, 2);
                ao.started = true;
                ao.queued.push_back(QueuedAudioOutBuffer {
                    due_tick: None,
                    client_ptr: 0xCAFE_BABE,
                    data_addr: 0,
                    data_size: 0,
                    sample_count: 512,
                    submitted_to_sink: false,
                });
                Box::new(ao)
            })
            .unwrap();
        let sess = env.open("test:out");
        let ev_h = env.call(sess, 4, &[]).copy_handles[0];
        let ev_obj = resolve_move_session(&env.kernel, ev_h);
        assert!(matches!(
            env.kernel.objects().get(ev_obj),
            Ok(KObject::Event(ev)) if !ev.signaled
        ));
        assert_eq!(Env::u32_of(&env.call(sess, 9, &[])), 1);

        let flush_r = env.call(sess, 11, &[]);
        assert_eq!(flush_r.result, ResultCode::SUCCESS);
        assert_eq!(flush_r.raw_out[0], 1);
        assert!(matches!(
            env.kernel.objects().get(ev_obj),
            Ok(KObject::Event(ev)) if ev.signaled
        ));
        assert_eq!(Env::u32_of(&env.call(sess, 9, &[])), 0);
        assert_eq!(Env::u64_of(&env.call(sess, 10, &[])), 0);
        assert_eq!(
            env.call(sess, 6, &0xCAFE_BABE_u64.to_le_bytes()).raw_out[0],
            1
        );
        let b_rel = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        let rel = env.call_bufs(sess, 5, &[], &[], &[], &b_rel, &[]);
        assert_eq!(Env::u32_of(&rel), 1);
        assert_eq!(
            u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
            0xCAFE_BABE
        );
    }

    #[test]
    fn decode_cstr_bound_and_work_buffer_tail_boundaries() {
        assert_eq!(
            decode_cstr(&[b'X'; AUDIO_DEVICE_NAME_SIZE + 64]).len(),
            AUDIO_DEVICE_NAME_SIZE
        );
        assert_eq!(decode_cstr(b"DeviceOut\0trailing"), "DeviceOut");
        assert_eq!(decode_cstr(b"NoNull"), "NoNull");

        // Exact calc_perf_and_cmd_buffer_bytes boundaries: rev 4 vs rev 5/6, perf_frames 0 vs 1.
        assert_eq!(
            calc_perf_and_cmd_buffer_bytes(4, 32, 4, 3, 1, 0),
            Some(0x1807E)
        );
        assert_eq!(
            calc_perf_and_cmd_buffer_bytes(5, 32, 4, 3, 1, 0),
            Some(0xF67E)
        );
        assert_eq!(
            calc_perf_and_cmd_buffer_bytes(6, 32, 4, 3, 1, 0),
            Some(0xF67E)
        );
        assert_eq!(
            calc_perf_and_cmd_buffer_bytes(5, 32, 4, 3, 1, 1),
            Some(0xFF7E)
        );
        assert_eq!(
            calc_perf_and_cmd_buffer_bytes(5, u64::MAX, 1, 1, 1, 1),
            None
        );

        // Exact calc_work_buffer_size rev threshold checks: rev 1 < 2 == 3, rev 8 < 9 == 10.
        let mut p_raw = make_params(0, u32::from_le_bytes(*b"REV1"), 0);
        p_raw[0x18..0x1C].copy_from_slice(&64_u32.to_le_bytes());
        p_raw[0x24..0x28].copy_from_slice(&64_u32.to_le_bytes());
        let p1 = AudioRendererParams::parse(&p_raw).unwrap();
        let mut p2 = p1;
        p2.revision = u32::from_le_bytes(*b"REV2");
        let mut p3 = p1;
        p3.revision = u32::from_le_bytes(*b"REV3");
        let mut p8 = p1;
        p8.revision = u32::from_le_bytes(*b"REV8");
        let mut p9 = p1;
        p9.revision = u32::from_le_bytes(*b"REV9");
        let mut p10 = p1;
        p10.revision = u32::from_le_bytes(*b"REV:");
        let s1 = calc_work_buffer_size(&p1).unwrap();
        let s2 = calc_work_buffer_size(&p2).unwrap();
        let s3 = calc_work_buffer_size(&p3).unwrap();
        let s8 = calc_work_buffer_size(&p8).unwrap();
        let s9 = calc_work_buffer_size(&p9).unwrap();
        let s10 = calc_work_buffer_size(&p10).unwrap();
        assert!(s2 > s1);
        assert_eq!(s3, s2);
        assert_eq!(s9.saturating_sub(s8), 0x4000);
        assert_eq!(s10, s9);
    }

    #[derive(Debug, Default)]
    struct DefaultObservingSink {
        submitted: Mutex<Vec<u64>>,
    }

    impl AudioPcmSink for DefaultObservingSink {
        fn submit_pcm_metadata(
            &self,
            _sample_rate: u32,
            _channel_count: u32,
            _volume: f32,
            sample_count: u64,
        ) {
            self.submitted.lock().unwrap().push(sample_count);
        }
    }

    #[derive(Debug, Default)]
    struct PacedMockSink {
        submitted: Mutex<Vec<u64>>,
        ready_to_release: std::sync::atomic::AtomicUsize,
    }

    impl AudioPcmSink for PacedMockSink {
        fn submit_pcm_metadata(
            &self,
            _sample_rate: u32,
            _channel_count: u32,
            _volume: f32,
            sample_count: u64,
        ) {
            self.submitted.lock().unwrap().push(sample_count);
        }

        fn paces_buffer_release(&self) -> bool {
            true
        }

        fn take_released_buffer_count(&self) -> usize {
            self.ready_to_release
                .swap(0, std::sync::atomic::Ordering::AcqRel)
        }
    }

    #[test]
    fn audout_counts_instant_releases_and_respects_pacing_sink_hook() {
        let mut env = Env::new();
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 0);
        let mgr = env.open("audout:u");
        let mut open_raw = Vec::new();
        open_raw.extend_from_slice(&48_000_u32.to_le_bytes());
        open_raw.extend_from_slice(&2_u16.to_le_bytes());
        open_raw.extend_from_slice(&0_u16.to_le_bytes());
        let b_name = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: AUDIO_DEVICE_NAME_SIZE as u64,
            flags: 0,
        };
        let open_resp = env.call_bufs(mgr, 1, &open_raw, &[], &[], &[b_name], &[]);
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        let out_sess = resolve_move_session(&env.kernel, open_resp.move_handles[0]);

        let mut desc = vec![0_u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        desc[0x18..0x20].copy_from_slice(&480_u64.to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &desc);
        let a_desc = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: desc.len() as u64,
            flags: 0,
        };

        // Append while Stopped queues without instant release.
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x1111_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[],
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 0);

        // Stop drains queued buffer with count_as_played = false -> NOT an instant release.
        assert_eq!(env.call(out_sess, 2, &[]).result, ResultCode::SUCCESS);
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 0);

        // Append while Stopped then Start -> drains queued buffer as 1 instant release.
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x2222_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[],
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 0);
        assert_eq!(env.call(out_sess, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 1);

        // Append while Started -> immediate release increments counter to 2.
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x3333_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[],
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 2);

        // Default AudioPcmSink (paces_buffer_release() == false) still increments instant releases.
        let non_pacing = Arc::new(DefaultObservingSink::default());
        assert!(!non_pacing.paces_buffer_release());
        env.state
            .lock()
            .unwrap()
            .set_pcm_sink(Arc::clone(&non_pacing) as Arc<dyn AudioPcmSink>);
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x4444_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[],
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 3);
        assert_eq!(non_pacing.submitted.lock().unwrap().as_slice(), &[120]);
        assert_eq!(non_pacing.take_released_buffer_count(), 0);
    }

    #[test]
    fn audout_paced_sink_holds_buffers_until_explicit_consumption() {
        let mut env = Env::new();
        let mgr = env.open("audout:u");
        let mut open_raw = Vec::new();
        open_raw.extend_from_slice(&48_000_u32.to_le_bytes());
        open_raw.extend_from_slice(&2_u16.to_le_bytes());
        open_raw.extend_from_slice(&0_u16.to_le_bytes());
        let b_name = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x100,
            flags: 0,
        };
        let open_r = env.call_bufs(mgr, 1, &open_raw, &[], &[], &[b_name], &[]);
        let out_sess = resolve_move_session(&env.kernel, open_r.move_handles[0]);
        let mut pcm_desc = [0_u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        pcm_desc[0x18..0x20].copy_from_slice(&480_u64.to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &pcm_desc);
        let a_desc = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            flags: 0,
        };
        let b_rel = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 64,
            flags: 0,
        };

        let pacing = Arc::new(PacedMockSink::default());
        env.state
            .lock()
            .unwrap()
            .set_pcm_sink(Arc::clone(&pacing) as Arc<dyn AudioPcmSink>);
        assert_eq!(env.call(out_sess, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x5555_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[],
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.state.lock().unwrap().audout_instant_releases(), 0);
        assert_eq!(pacing.submitted.lock().unwrap().as_slice(), &[120]);
        // Without explicit sink consumption, buffer stays queued and is NOT released.
        assert_eq!(
            u32::from_le_bytes(env.call(out_sess, 9, &[]).raw_out[..4].try_into().unwrap()),
            1
        );
        let rel0 = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(rel0.result, ResultCode::SUCCESS);
        assert_eq!(u32::from_le_bytes(rel0.raw_out[..4].try_into().unwrap()), 0);
        assert_eq!(pacing.submitted.lock().unwrap().as_slice(), &[120]);
        assert_eq!(
            u64::from_le_bytes(env.call(out_sess, 10, &[]).raw_out[..8].try_into().unwrap()),
            0
        );

        // Explicit sink consumption releases exactly 1 buffer and advances played_samples.
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let rel1 = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(rel1.result, ResultCode::SUCCESS);
        assert_eq!(u32::from_le_bytes(rel1.raw_out[..4].try_into().unwrap()), 1);
        assert_eq!(
            u64::from_le_bytes(env.mem.read_raw(BUF_B0_VA, 8).try_into().unwrap()),
            0x5555
        );
        assert_eq!(
            u32::from_le_bytes(env.call(out_sess, 9, &[]).raw_out[..4].try_into().unwrap()),
            0
        );
        assert_eq!(
            u64::from_le_bytes(env.call(out_sess, 10, &[]).raw_out[..8].try_into().unwrap()),
            120
        );
    }

    fn setup_paced_audout() -> (
        Env,
        KernelObjectHandle,
        Arc<PacedMockSink>,
        BufferDescriptorABW,
        BufferDescriptorABW,
    ) {
        let mut env = Env::new();
        let mgr = env.open("audout:u");
        let mut open_raw = Vec::new();
        open_raw.extend_from_slice(&48_000_u32.to_le_bytes());
        open_raw.extend_from_slice(&2_u16.to_le_bytes());
        open_raw.extend_from_slice(&0_u16.to_le_bytes());
        let b_name = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x100,
            flags: 0,
        };
        let open_r = env.call_bufs(mgr, 1, &open_raw, &[], &[], &[b_name], &[]);
        let out_sess = resolve_move_session(&env.kernel, open_r.move_handles[0]);
        let mut pcm_desc = [0_u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        pcm_desc[0x18..0x20].copy_from_slice(&480_u64.to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &pcm_desc);
        let a_desc = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            flags: 0,
        };
        let b_rel = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 64,
            flags: 0,
        };
        let pacing = Arc::new(PacedMockSink::default());
        env.state
            .lock()
            .unwrap()
            .set_pcm_sink(Arc::clone(&pacing) as Arc<dyn AudioPcmSink>);
        assert_eq!(env.call(out_sess, 1, &[]).result, ResultCode::SUCCESS);
        (env, out_sess, pacing, a_desc, b_rel)
    }

    #[test]
    fn audout_paced_sink_polls_on_count_and_played_before_get_released() {
        let (mut env, out_sess, pacing, a_desc, b_rel) = setup_paced_audout();

        // (a1) cmd 9 observes release BEFORE cmd 5.
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x1001_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[]
            )
            .result,
            ResultCode::SUCCESS
        );
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        assert_eq!(
            u32::from_le_bytes(env.call(out_sess, 9, &[]).raw_out[..4].try_into().unwrap()),
            0
        );
        let r1 = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(u32::from_le_bytes(r1.raw_out[..4].try_into().unwrap()), 1);

        // (a2) cmd 10 observes release BEFORE cmd 5.
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x1002_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[]
            )
            .result,
            ResultCode::SUCCESS
        );
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        assert_eq!(
            u64::from_le_bytes(env.call(out_sess, 10, &[]).raw_out[..8].try_into().unwrap()),
            240
        );
        let r2 = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(u32::from_le_bytes(r2.raw_out[..4].try_into().unwrap()), 1);
    }

    #[test]
    fn audout_paced_sink_discards_stale_tokens_on_stop_and_flush() {
        let (mut env, out_sess, pacing, a_desc, b_rel) = setup_paced_audout();

        // (b1) Stop discards stale release token so next Start + Append stays queued.
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x2001_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[]
            )
            .result,
            ResultCode::SUCCESS
        );
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        assert_eq!(env.call(out_sess, 2, &[]).result, ResultCode::SUCCESS);
        let drain_stop = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(
            u32::from_le_bytes(drain_stop.raw_out[..4].try_into().unwrap()),
            1
        );
        // Also verify Stop while queued is empty discards stale token; cmd 9/10 while Stopped do not drain.
        assert_eq!(env.call(out_sess, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x2002_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[]
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            u32::from_le_bytes(env.call(out_sess, 9, &[]).raw_out[..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            u64::from_le_bytes(env.call(out_sess, 10, &[]).raw_out[..8].try_into().unwrap()),
            0
        );
        let r_none = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(
            u32::from_le_bytes(r_none.raw_out[..4].try_into().unwrap()),
            0
        );

        // (b2) Flush discards stale release token (even when queued is empty!) so next Append stays queued.
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        assert_eq!(env.call(out_sess, 11, &[]).raw_out[0], 1);
        let drain_flush = env.call_bufs(out_sess, 5, &[], &[], &[], &[b_rel], &[]);
        assert_eq!(
            u32::from_le_bytes(drain_flush.raw_out[..4].try_into().unwrap()),
            1
        );
        // Queued is now empty; inject another stale token and Flush again.
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        assert_eq!(env.call(out_sess, 11, &[]).raw_out[0], 1);
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x2003_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[]
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            u32::from_le_bytes(env.call(out_sess, 9, &[]).raw_out[..4].try_into().unwrap()),
            1
        );
        // While Stopped, cmd 9 and cmd 10 must NOT drain a newly appended buffer even if token is present.
        assert_eq!(env.call(out_sess, 2, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call_bufs(
                out_sess,
                3,
                &0x2004_u64.to_le_bytes(),
                &[],
                &[a_desc],
                &[],
                &[]
            )
            .result,
            ResultCode::SUCCESS
        );
        pacing
            .ready_to_release
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        assert_eq!(
            u32::from_le_bytes(env.call(out_sess, 9, &[]).raw_out[..4].try_into().unwrap()),
            1
        );
        assert_eq!(
            u64::from_le_bytes(env.call(out_sess, 10, &[]).raw_out[..8].try_into().unwrap()),
            0
        );
    }

    #[test]
    fn audio_device_and_audctl_expanded_commands() {
        let mut env = Env::new();

        // 1. IAudioDevice::{12, 13, 14, 17..20} via audren:u::QueryAudioDeviceInterface (cmd 2)
        let audren_sess = env.open("audren:u");
        let dev_resp = env.call(audren_sess, 2, &1_u32.to_le_bytes());
        assert_eq!(dev_resp.result, ResultCode::SUCCESS);
        let dev_sess = resolve_move_session(&env.kernel, dev_resp.move_handles[0]);

        let out_ev = env.call(dev_sess, 12, &[]);
        assert_eq!(out_ev.result, ResultCode::SUCCESS);
        assert_eq!(out_ev.copy_handles.len(), 1);

        let b_name = [BufferDescriptorABW {
            size: 0x100,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let act_name = env.call_bufs(dev_sess, 13, &[], &[], &[], &b_name, &[]);
        assert_eq!(act_name.result, ResultCode::SUCCESS);

        let b_list = [BufferDescriptorABW {
            size: 0x300,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let list_out = env.call_bufs(dev_sess, 14, &[], &[], &[], &b_list, &[]);
        assert_eq!(list_out.result, ResultCode::SUCCESS);
        assert_eq!(
            list_out.raw_out.get(0..4),
            Some(3_i32.to_le_bytes().as_slice())
        );

        let notif = env.call(dev_sess, 17, &0x42_u64.to_le_bytes());
        assert_eq!(notif.result, ResultCode::SUCCESS);
        assert_eq!(notif.copy_handles.len(), 1);
        assert_eq!(
            env.call(dev_sess, 17, &0x42_u64.to_le_bytes()).result,
            AUDIO_RESULT_INVALID_ARGUMENT
        );
        assert_eq!(
            env.call(dev_sess, 18, &0x42_u64.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.call(dev_sess, 18, &0x42_u64.to_le_bytes()).result,
            AUDIO_RESULT_NOT_FOUND
        );
        assert_eq!(
            env.call(dev_sess, 20, &[]).raw_out.first().copied(),
            Some(0)
        );
        assert_eq!(env.call(dev_sess, 19, &[1]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call(dev_sess, 20, &[]).raw_out.first().copied(),
            Some(1)
        );

        // 2. audctl::{5, 12..14, 17, 18, 22, 30, 31, 34}
        let ctl_sess = env.open("audctl");
        let mut raw_mute = Vec::new();
        raw_mute.extend_from_slice(&1_u32.to_le_bytes());
        raw_mute.extend_from_slice(&2_u32.to_le_bytes());
        assert_eq!(env.call(ctl_sess, 5, &raw_mute).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call(ctl_sess, 4, &2_u32.to_le_bytes())
                .raw_out
                .first()
                .copied(),
            Some(1)
        );
        assert_eq!(
            env.call(ctl_sess, 12, &[]).raw_out.get(0..4),
            Some(0_u32.to_le_bytes().as_slice())
        );
        let mut raw_mode = Vec::new();
        raw_mode.extend_from_slice(&1_u32.to_le_bytes());
        raw_mode.extend_from_slice(&2_u32.to_le_bytes());
        assert_eq!(
            env.call(ctl_sess, 14, &raw_mode).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.call(ctl_sess, 13, &1_u32.to_le_bytes())
                .raw_out
                .get(0..4),
            Some(2_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.call(ctl_sess, 17, &1_u32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.call(ctl_sess, 18, &[]).raw_out.get(0..4),
            Some(1_u32.to_le_bytes().as_slice())
        );
        assert_eq!(env.call(ctl_sess, 22, &[]).result, ResultCode::SUCCESS);
        assert_eq!(env.call(ctl_sess, 30, &[1]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call(ctl_sess, 31, &[]).raw_out.first().copied(),
            Some(1)
        );
        let ctl_ev = env.call(ctl_sess, 34, &[]);
        assert_eq!(ctl_ev.result, ResultCode::SUCCESS);
        assert_eq!(ctl_ev.copy_handles.len(), 1);
    }

    #[test]
    fn audin_manager_and_audio_in_silent_capture() {
        let mut env = Env::new();
        env.router
            .registry_mut()
            .register("audin:u", {
                let st = Arc::clone(&env.state);
                move || Box::new(AudioInManager::with_state(Arc::clone(&st)))
            })
            .expect("register audin:u");

        let audin_mgr = env.open("audin:u");
        let b_list = [BufferDescriptorABW {
            size: 0x100,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let c_list = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0x100,
        }];
        for (cmd, use_c) in [(0_u32, false), (2, true), (4, true)] {
            let r = if use_c {
                env.call_bufs(audin_mgr, cmd, &[], &[], &[], &[], &c_list)
            } else {
                env.call_bufs(audin_mgr, cmd, &[], &[], &[], &b_list, &[])
            };
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(r.raw_out.get(0..4), Some(1_u32.to_le_bytes().as_slice()));
        }

        let mut open_in_raw = Vec::new();
        open_in_raw.extend_from_slice(&48_000_u32.to_le_bytes());
        open_in_raw.extend_from_slice(&2_u16.to_le_bytes());
        open_in_raw.extend_from_slice(&0_u16.to_le_bytes());
        open_in_raw.extend_from_slice(&1_u64.to_le_bytes());

        env.mem
            .write_raw(BUF_A0_VA, &encode_device_name("DeviceIn"));
        let a_in_name = [BufferDescriptorABW {
            size: 0x100,
            address: BUF_A0_VA,
            flags: 0,
        }];
        let x_in_name = [BufferDescriptorX {
            counter: 0,
            size: 0x100,
            address: BUF_X0_VA,
        }];
        env.mem
            .write_raw(BUF_X0_VA, &encode_device_name("DeviceIn"));

        let open_in_1 = env.call_bufs(audin_mgr, 1, &open_in_raw, &[], &a_in_name, &b_list, &[]);
        assert_eq!(open_in_1.result, ResultCode::SUCCESS);
        let in_sess = resolve_move_session(&env.kernel, open_in_1.move_handles[0]);

        let open_in_3 = env.call_bufs(audin_mgr, 3, &open_in_raw, &x_in_name, &[], &[], &c_list);
        assert_eq!(open_in_3.result, ResultCode::SUCCESS);

        // Cmd 5: OpenAudioInProtocolSpecified with non-zero 8-byte Protocol.
        let mut open_in_5_raw = Vec::new();
        open_in_5_raw.extend_from_slice(&1_u32.to_le_bytes());
        open_in_5_raw.extend_from_slice(&2_u32.to_le_bytes());
        open_in_5_raw.extend_from_slice(&open_in_raw);
        let open_in_5 = env.call_bufs(audin_mgr, 5, &open_in_5_raw, &x_in_name, &[], &[], &c_list);
        assert_eq!(open_in_5.result, ResultCode::SUCCESS);

        // IAudioIn cmds 0..14
        assert_eq!(
            env.call(in_sess, 0, &[]).raw_out.get(0..4),
            Some(AUDIO_IN_STATE_STOPPED.to_le_bytes().as_slice())
        );
        assert_eq!(env.call(in_sess, 4, &[]).copy_handles.len(), 1);
        assert_eq!(env.call(in_sess, 14, &[]).raw_out.first().copied(), Some(0));

        let buf_desc = vec![0u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        env.mem.write_raw(BUF_A0_VA, &buf_desc);
        env.mem.write_raw(BUF_X0_VA, &buf_desc);
        let a_buf = [BufferDescriptorABW {
            size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            address: BUF_A0_VA,
            flags: 0,
        }];
        let x_buf = [BufferDescriptorX {
            counter: 0,
            size: u16::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            address: BUF_X0_VA,
        }];

        for (cmd, ptr) in [(3_u32, 0x9000_u64), (7, 0x9001)] {
            assert_eq!(
                env.call_bufs(in_sess, cmd, &ptr.to_le_bytes(), &[], &a_buf, &[], &[])
                    .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            env.call(in_sess, 11, &[]).raw_out.get(0..4),
            Some(2_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.call(in_sess, 6, &0x9000_u64.to_le_bytes())
                .raw_out
                .first()
                .copied(),
            Some(1)
        );
        assert_eq!(env.call(in_sess, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.call(in_sess, 0, &[]).raw_out.get(0..4),
            Some(AUDIO_IN_STATE_STARTED.to_le_bytes().as_slice())
        );
        for (cmd, ptr) in [(8_u32, 0x9002_u64), (10, 0x9003)] {
            assert_eq!(
                env.call_bufs(in_sess, cmd, &ptr.to_le_bytes(), &x_buf, &[], &[], &[])
                    .result,
                ResultCode::SUCCESS
            );
        }
        let b_rel = [BufferDescriptorABW {
            size: 16,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let c_rel = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 16,
        }];
        assert_eq!(
            env.call_bufs(in_sess, 5, &[], &[], &[], &b_rel, &[])
                .raw_out
                .get(0..4),
            Some(2_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.call_bufs(in_sess, 9, &[], &[], &[], &[], &c_rel)
                .raw_out
                .get(0..4),
            Some(2_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.call(in_sess, 12, &0.5_f32.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.call(in_sess, 13, &[]).raw_out.get(0..4),
            Some(0.5_f32.to_le_bytes().as_slice())
        );
        assert_eq!(env.call(in_sess, 14, &[]).raw_out.first().copied(), Some(1));
        assert_eq!(env.call(in_sess, 2, &[]).result, ResultCode::SUCCESS);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Switch 2 auddmg:u and audsmx:u stream lifecycle integration test"
    )]
    fn nx2_auddmg_and_audsmx_full_stream_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().unwrap();
        let state = Arc::new(Mutex::new(AudioState::new()));
        let s1 = Arc::clone(&state);
        router
            .registry_mut()
            .register("auddmg:u", move || {
                Box::new(Nx2AudioDeviceManagerService::with_state(Arc::clone(&s1)))
            })
            .unwrap();
        let s2 = Arc::clone(&state);
        router
            .registry_mut()
            .register("audsmx:u", move || {
                Box::new(Nx2AudioSoundMixerService::with_state(Arc::clone(&s2)))
            })
            .unwrap();
        let mut mem = MockGuestMem::new();

        // Map guest heap for the sysmix ring buffer.
        let ring_va = kernel.page_table().heap_region().start;
        let resv = kernel
            .page_table_mut()
            .begin_heap_growth(viberden_types::ByteLen::new(0x20_0000), |_| {
                Some(viberden_types::GuestPAddr::new(0x8000_0000))
            })
            .unwrap();
        let receipt = crate::page_table::ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: viberden_memory_model::KernelZeroKind::HeapGrowthZero,
        };
        kernel
            .page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();

        let (_, dmg_root) = open_direct_session(&mut kernel, &mut router, "auddmg:u");
        let dmg_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dmg_root,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 0, &[0u8; 16]),
        );
        assert_eq!(dmg_open.result, ResultCode::SUCCESS);
        let dmg_mgr = resolve_move_session(&kernel, dmg_open.move_handles[0]);

        // ListVirtualOutputDevices (0) + GetDefaultVirtualOutputDevice (100) + Properties (401).
        let b_name = [BufferDescriptorABW {
            size: AUDIO_DEVICE_NAME_SIZE as u64,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let list_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dmg_mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b_name, &[], 0, &0u32.to_le_bytes()),
        );
        assert_eq!(list_resp.result, ResultCode::SUCCESS);
        assert_eq!(&list_resp.raw_out[0..4], &1u32.to_le_bytes());
        let name_bytes = mem.read_raw(BUF_B0_VA, AUDIO_DEVICE_NAME_SIZE);
        assert!(name_bytes.starts_with(b"AudioVirtualOutput0\0"));

        mem.write_raw(BUF_A0_VA, b"AudioVirtualOutput0\0");
        let a_name = [BufferDescriptorABW {
            size: 20,
            address: BUF_A0_VA,
            flags: 0,
        }];
        let b_props = [BufferDescriptorABW {
            size: NX2_AUDIO_PROPERTY_BLOCK_SIZE as u64,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let props_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dmg_mgr,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &a_name,
                &b_props,
                &[],
                401,
                &0u32.to_le_bytes(),
            ),
        );
        assert_eq!(props_resp.result, ResultCode::SUCCESS);
        let props = mem.read_raw(BUF_B0_VA, NX2_AUDIO_PROPERTY_BLOCK_SIZE);
        assert_eq!(
            u32::from_le_bytes(props[0x108..0x10C].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(props[0x10C..0x110].try_into().unwrap()),
            48_000
        );
        assert!(props[0x110..].starts_with(b"AudioTvOutput\0"));
        assert_eq!(
            u32::from_le_bytes(props[0x220..0x224].try_into().unwrap()),
            1
        );

        // Open audsmx:u user session and create + open + attach + engage a stream.
        let (_, smx_root) = open_direct_session(&mut kernel, &mut router, "audsmx:u");
        let smx_open = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            smx_root,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 0, &[0u8; 16]),
        );
        assert_eq!(smx_open.result, ResultCode::SUCCESS);
        let smx_sess = resolve_move_session(&kernel, smx_open.move_handles[0]);

        // Unmapped / too-small buffer fails closed with AUDIO_RESULT_INVALID_ARGUMENT.
        let mut bad_create = [0u8; 32];
        bad_create[16..24].copy_from_slice(&ring_va.get().to_le_bytes());
        bad_create[24..32].copy_from_slice(&0x100u64.to_le_bytes());
        let bad_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            smx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &a_name, &[], &[], 1, &bad_create),
        );
        assert_eq!(bad_resp.result, AUDIO_RESULT_INVALID_ARGUMENT);

        // Valid CreateStream.
        let mut create_in = [0u8; 32];
        create_in[16..24].copy_from_slice(&ring_va.get().to_le_bytes());
        create_in[24..32].copy_from_slice(&0x4_0000u64.to_le_bytes());
        let create_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            smx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &a_name, &[], &[], 1, &create_in),
        );
        assert_eq!(create_resp.result, ResultCode::SUCCESS);
        let stream_id = u32::from_le_bytes(create_resp.raw_out[0..4].try_into().unwrap());
        assert_eq!(stream_id, 1);
        let stream_sess = resolve_move_session(&kernel, create_resp.move_handles[0]);
        assert_eq!(
            state.lock().unwrap().nx2_sysmix_stream_info(stream_id),
            Some((ring_va.get(), 0x4_0000, false, false))
        );

        // OpenStream (PCM16, 2ch, 48kHz, 1024 frames).
        let mut open_in = [0u8; 24];
        open_in[0..4].copy_from_slice(&2u32.to_le_bytes());
        open_in[4..8].copy_from_slice(&2u32.to_le_bytes());
        open_in[8..12].copy_from_slice(&48_000u32.to_le_bytes());
        open_in[12..16].copy_from_slice(&1024u32.to_le_bytes());
        let open_stream = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            stream_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &open_in),
        );
        assert_eq!(open_stream.result, ResultCode::SUCCESS);
        // State == 1 (open, not engaged).
        let st1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            stream_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(&st1.raw_out[0..4], &1u32.to_le_bytes());

        // AttachStream via auddmg:u engages the stream -> state == 2.
        let mut attach_in = [0u8; 8];
        attach_in[0..4].copy_from_slice(&stream_id.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dmg_mgr,
                &mut mem,
                &build_cmif_req(false, &[], &[], &a_name, &[], &[], 700, &attach_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let st2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            stream_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(&st2.raw_out[0..4], &2u32.to_le_bytes());

        // AcquireDataEvent (cmd 7) signals immediately when mode != 0 and frames >= threshold.
        let mut data_ev_in = [0u8; 8];
        data_ev_in[0..4].copy_from_slice(&1u32.to_le_bytes());
        data_ev_in[4..8].copy_from_slice(&256i32.to_le_bytes());
        let data_ev_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            stream_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &data_ev_in),
        );
        assert_eq!(data_ev_resp.result, ResultCode::SUCCESS);
        assert_eq!(data_ev_resp.copy_handles.len(), 1);

        // SetStreamGain / GetStreamGain + PrimeStream / PurgeStream + Detach + Close.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                stream_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &0.75_f32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let gain = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            stream_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        assert_eq!(&gain.raw_out[0..4], &0.75_f32.to_bits().to_le_bytes());
        let prime = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            stream_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &512i32.to_le_bytes()),
        );
        assert_eq!(&prime.raw_out[0..4], &512u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dmg_mgr,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    800,
                    &stream_id.to_le_bytes()
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                stream_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn audio_device_output_notifications_cmds_17_and_18() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("audren:u", || Box::new(AudioRendererManager::new()))
            .unwrap();
        let (_gh, mgr) = open_direct_session(&mut kernel, &mut router, "audren:u");
        let mut mem = MockGuestMem::new();

        // OpenAudioRendererAudioDevice (cmd 4: aruid + revision).
        let mut dev_in = [0u8; 16];
        dev_in[0..8].copy_from_slice(&1_u64.to_le_bytes());
        dev_in[8..12].copy_from_slice(&0x5245_5639_u32.to_le_bytes());
        let dev_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            mgr,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &dev_in),
        );
        assert_eq!(dev_resp.result, ResultCode::SUCCESS);
        let dev_sess = resolve_move_session(&kernel, dev_resp.move_handles[0]);

        // cmd 17: AcquireAudioOutputDeviceNotification(42) -> copy handle.
        let id = 42_u64.to_le_bytes();
        let r17 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dev_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 17, &id),
        );
        assert_eq!(r17.result, ResultCode::SUCCESS);
        assert_eq!(r17.copy_handles.len(), 1);

        // Duplicate notification_id fails with AUDIO_RESULT_INVALID_ARGUMENT.
        let r17_dup = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dev_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 17, &id),
        );
        assert_eq!(r17_dup.result, AUDIO_RESULT_INVALID_ARGUMENT);

        // cmd 18: ReleaseAudioOutputDeviceNotification(42) succeeds, second call -> NOT_FOUND.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dev_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &id),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dev_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &id),
            )
            .result,
            AUDIO_RESULT_NOT_FOUND
        );

        // Acquire another and verify reclaim_session releases service event ref cleanly.
        let id2 = 99_u64.to_le_bytes();
        let r17_b = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dev_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 17, &id2),
        );
        assert_eq!(r17_b.result, ResultCode::SUCCESS);
        let crate::handle_table::ResolvedHandle::Object(ev_obj) = kernel
            .handle_table()
            .resolve(r17_b.copy_handles[0])
            .unwrap()
        else {
            panic!("expected event");
        };
        assert_eq!(kernel.service_ref_count(ev_obj), 1);
        router.reclaim_session(&mut kernel, dev_sess);
        assert_eq!(kernel.service_ref_count(ev_obj), 0);
    }

    #[test]
    fn audout_reads_guest_pcm_samples_and_clears_stream_on_stop() {
        #[expect(
            clippy::type_complexity,
            reason = "records the raw arguments of each submit"
        )]
        #[derive(Debug, Default)]
        struct PcmCaptureSink {
            submitted: Mutex<Vec<(u32, u32, u32, f32, Vec<i16>)>>,
            cleared: Mutex<Vec<u32>>,
        }

        impl AudioPcmSink for PcmCaptureSink {
            fn submit_pcm_metadata(&self, _: u32, _: u32, _: f32, _: u64) {}

            fn submit_pcm_i16(
                &self,
                stream_id: u32,
                sample_rate: u32,
                channel_count: u32,
                volume: f32,
                samples: &[i16],
            ) {
                self.submitted.lock().unwrap().push((
                    stream_id,
                    sample_rate,
                    channel_count,
                    volume,
                    samples.to_vec(),
                ));
            }

            fn clear_stream(&self, stream_id: u32) {
                self.cleared.lock().unwrap().push(stream_id);
            }
        }

        let mut env = Env::new();
        let sink = Arc::new(PcmCaptureSink::default());
        env.state
            .lock()
            .unwrap()
            .set_pcm_sink(Arc::clone(&sink) as Arc<dyn AudioPcmSink>);
        let mgr = env.open("audout:u");
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let open_r = env.call_bufs(mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out = resolve_move_session(&env.kernel, open_r.move_handles[0]);
        assert_eq!(env.call(out, 1, &[]).result, ResultCode::SUCCESS); // StartAudioOut

        // Write 4 stereo i16 samples into guest RAM and pass via AudioOutBuffer.samples (0x08).
        let pcm_va = BUF_A0_VA + 0x100;
        let expected: [i16; 8] = [1000, -1000, 12345, -12345, 500, 750, -300, 400];
        let mut pcm_bytes = Vec::with_capacity(expected.len() * 2);
        for s in expected {
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
        }
        env.mem.write_raw(pcm_va, &pcm_bytes);

        let mut desc = [0u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        desc[0x08..0x10].copy_from_slice(&pcm_va.to_le_bytes());
        desc[0x10..0x18].copy_from_slice(&(pcm_bytes.len() as u64).to_le_bytes());
        desc[0x18..0x20].copy_from_slice(&(pcm_bytes.len() as u64).to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &desc);
        let a_buf = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
            flags: 0,
        }];
        assert_eq!(
            env.call_bufs(out, 3, &0x1234_u64.to_le_bytes(), &[], &a_buf, &[], &[])
                .result,
            ResultCode::SUCCESS
        );

        let captured = sink.submitted.lock().unwrap();
        assert_eq!(captured.len(), 1);
        let (sid, sr, ch, vol, ref got) = captured[0];
        assert!(sid >= 1);
        assert_eq!(sr, 48_000);
        assert_eq!(ch, 2);
        assert!((vol - 1.0).abs() < 1e-6);
        assert_eq!(got.as_slice(), &expected);
        drop(captured);

        // StopAudioOut clears queued host stream samples.
        assert_eq!(env.call(out, 2, &[]).result, ResultCode::SUCCESS);
        assert_eq!(sink.cleared.lock().unwrap().as_slice(), &[sid]);
    }

    /// Two buffers that end together are one event. A program that takes one buffer per event would
    /// leave the other behind each time, until all of them are and no event comes anymore.
    #[test]
    fn audout_asks_for_more_every_audio_frame_while_nothing_is_left_to_play() {
        let mut env = Env::new();
        env.state.lock().unwrap().enable_guest_clock_pacing();
        let mgr = env.open("audout:u");
        let b_name = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(AUDIO_DEVICE_NAME_SIZE).unwrap(),
            flags: 0,
        }];
        let open_r = env.call_bufs(mgr, 1, &[0u8; 8], &[], &[], &b_name, &[]);
        let out = resolve_move_session(&env.kernel, open_r.move_handles[0]);
        let ev_r = env.call(out, 4, &[]);
        let crate::handle_table::ResolvedHandle::Object(event) = env
            .kernel
            .handle_table()
            .resolve(ev_r.copy_handles[0])
            .unwrap()
        else {
            panic!("expected KEvent");
        };

        let cntfrq = env.kernel.platform().cntfrq_hz;
        let frame = samples_to_ticks(240, 48_000, cntfrq);
        let duration = samples_to_ticks(1024, 48_000, cntfrq);
        let next = |env: &Env| env.state.lock().unwrap().next_event_tick();
        let append = |env: &mut Env, tag: u64| {
            let mut desc = [0u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
            desc[0x18..0x20].copy_from_slice(&(1024_u64 * 4).to_le_bytes());
            env.mem.write_raw(BUF_A0_VA, &desc);
            let a_buf = [BufferDescriptorABW {
                address: BUF_A0_VA,
                size: u64::try_from(AUDIO_OUT_BUFFER_STRUCT_SIZE).unwrap(),
                flags: 0,
            }];
            let resp = env.call_bufs(out, 3, &tag.to_le_bytes(), &[], &a_buf, &[], &[]);
            assert_eq!(resp.result, ResultCode::SUCCESS);
        };
        // Room for one, as the program gives it.
        let take_one = |env: &mut Env| {
            let one = [BufferDescriptorABW {
                address: BUF_B0_VA,
                size: 8,
                flags: 0,
            }];
            Env::u32_of(&env.call_bufs(out, 5, &[], &[], &[], &one, &[]))
        };
        // The clock reaches `tick`; whether the event fired by then.
        let fired_at = |env: &mut Env, tick: u64| {
            let _ = env.kernel.set_system_tick(tick);
            let _ = env.kernel.clear_event_object(event);
            (env.state.lock().unwrap()).signal_due_events(tick, &mut env.kernel);
            env.kernel.objects().get(event).unwrap().is_signaled() == Some(true)
        };

        // Stopped, it asks for nothing.
        assert_eq!(next(&env), None);
        append(&mut env, 1);
        append(&mut env, 2);
        assert_eq!(next(&env), None);
        assert_eq!(env.call(out, 1, &[]).result, ResultCode::SUCCESS);
        assert_eq!(next(&env), Some(duration));

        // The program comes late: both buffers ended, and it takes one of them.
        let late = duration * 2 + 7;
        assert!(fired_at(&mut env, late));
        assert_eq!(take_one(&mut env), 1);

        // It hears again one audio frame later, and gets the other. Asking does not put it off.
        assert_eq!(next(&env), Some(late + frame));
        let _ = env.kernel.set_system_tick(late + 1);
        assert_eq!(Env::u32_of(&env.call(out, 9, &[])), 0);
        assert!(!fired_at(&mut env, late + frame - 1));
        assert!(fired_at(&mut env, late + frame));
        assert_eq!(take_one(&mut env), 1);
        assert!(fired_at(&mut env, late + frame * 2));
        assert_eq!(take_one(&mut env), 0);

        // A new buffer plays to its end first.
        append(&mut env, 3);
        assert_eq!(next(&env), Some(late + frame * 2 + duration));

        // A flush leaves nothing to play, a stop ends the asking.
        assert_eq!(env.call(out, 11, &[]).result, ResultCode::SUCCESS);
        assert_eq!(next(&env), Some(late + frame * 3));
        assert_eq!(env.call(out, 2, &[]).result, ResultCode::SUCCESS);
        assert_eq!(next(&env), None);
    }

    #[test]
    fn audren_request_update_clears_system_event_when_guest_clock_paced() {
        let mut env = Env::new();
        env.state.lock().unwrap().enable_guest_clock_pacing();

        let mgr = env.open("audren:u");
        let rev = u32::from_le_bytes(*b"REV8");
        let params = make_params(0, rev, 0);
        let sz = Env::u64_of(&env.call(mgr, 1, &params));
        let mut open_ok = params;
        open_ok.resize(0x40, 0);
        open_ok[0x38..0x40].copy_from_slice(&sz.to_le_bytes());
        let ren_r = env.call(mgr, 0, &open_ok);
        assert_eq!(ren_r.result, ResultCode::SUCCESS);
        let ren = resolve_move_session(&env.kernel, ren_r.move_handles[0]);

        // QuerySystemEvent (7) returns a signaled event; Start (5) arms the periodic timer.
        let ev_r = env.call(ren, 7, &[]);
        assert_eq!(ev_r.result, ResultCode::SUCCESS);
        assert_eq!(ev_r.copy_handles.len(), 1);
        let ev_gh = ev_r.copy_handles[0];
        let crate::handle_table::ResolvedHandle::Object(ev_obj) =
            env.kernel.handle_table().resolve(ev_gh).unwrap()
        else {
            panic!("expected KEvent");
        };
        assert_eq!(env.call(ren, 5, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(true)
        );

        // RequestUpdate (4) clears adsp_rendered_event so WaitSynchronization blocks for 5 ms.
        let mut upd = [0u8; AUDIO_UPDATE_DATA_HEADER_SIZE];
        upd[0..4].copy_from_slice(&rev.to_le_bytes());
        env.mem.write_raw(BUF_A0_VA, &upd);
        let a_u = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(AUDIO_UPDATE_DATA_HEADER_SIZE).unwrap(),
            flags: 0,
        }];
        let b_u = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x200,
            flags: 0,
        }];
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_u, &b_u, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(false)
        );

        // Advancing the guest clock to the next 5 ms audio frame re-signals the event.
        let next_tick = env
            .state
            .lock()
            .unwrap()
            .next_event_tick()
            .expect("scheduled 5 ms audio frame tick");
        env.state
            .lock()
            .unwrap()
            .signal_due_events(next_tick, &mut env.kernel);
        assert_eq!(
            env.kernel.objects().get(ev_obj).unwrap().is_signaled(),
            Some(true)
        );
    }

    #[test]
    fn audren_paces_dsp_render_to_guest_clock_and_preserves_phase() {
        #[derive(Debug, Default)]
        struct PcmSubmitCounter {
            submits: AtomicU64,
        }
        impl AudioPcmSink for PcmSubmitCounter {
            fn submit_pcm_metadata(&self, _: u32, _: u32, _: f32, _: u64) {}
            fn submit_pcm_i16(&self, _: u32, _: u32, _: u32, _: f32, _: &[i16]) {
                self.submits.fetch_add(1, Ordering::Relaxed);
            }
        }

        let mut env = Env::new();
        let sink = Arc::new(PcmSubmitCounter::default());
        {
            let mut st = env.state.lock().unwrap();
            st.enable_guest_clock_pacing();
            st.set_pcm_sink(Arc::clone(&sink) as Arc<dyn AudioPcmSink>);
        }

        let mgr = env.open("audren:u");
        let rev = u32::from_le_bytes(*b"REV8");
        let params = make_params(0, rev, 0);
        let sz = Env::u64_of(&env.call(mgr, 1, &params));
        let mut open_ok = params;
        open_ok.resize(0x40, 0);
        open_ok[0x38..0x40].copy_from_slice(&sz.to_le_bytes());
        let ren_r = env.call(mgr, 0, &open_ok);
        let ren = resolve_move_session(&env.kernel, ren_r.move_handles[0]);
        assert_eq!(env.call(ren, 7, &[]).result, ResultCode::SUCCESS);
        assert_eq!(env.call(ren, 5, &[]).result, ResultCode::SUCCESS);

        // Minimal UpdateDataHeader + 1 active DeviceSink so render_frame submits PCM.
        let mut upd = vec![0u8; AUDIO_UPDATE_DATA_HEADER_SIZE + 0x140];
        upd[0x00..0x04].copy_from_slice(&rev.to_le_bytes());
        upd[0x1C..0x20].copy_from_slice(&0x140_u32.to_le_bytes());
        let sink_off = AUDIO_UPDATE_DATA_HEADER_SIZE;
        upd[sink_off] = 1; // DeviceSink
        upd[sink_off + 1] = 1; // in_use
        upd[sink_off + 0x20..sink_off + 0x20 + 13].copy_from_slice(b"AudioTvOutput");
        upd[sink_off + 0x120..sink_off + 0x124].copy_from_slice(&2_u32.to_le_bytes());
        upd[sink_off + 0x124] = 0;
        upd[sink_off + 0x125] = 1;
        env.mem.write_raw(BUF_A0_VA, &upd);
        let a_u = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(upd.len()).unwrap(),
            flags: 0,
        }];
        let b_u = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x400,
            flags: 0,
        }];

        // First RequestUpdate at t=0 renders 1 frame.
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_u, &b_u, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(sink.submits.load(Ordering::Relaxed), 1);

        // Back-to-back RequestUpdate 0.5 ms later (before 5 ms period) must NOT render another frame.
        let period = samples_to_ticks(240, 48_000, env.kernel.platform().cntfrq_hz);
        let _ = env.kernel.set_system_tick(period / 10);
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_u, &b_u, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(sink.submits.load(Ordering::Relaxed), 1);

        // Advancing past 1 full period renders exactly 1 more frame.
        let _ = env.kernel.set_system_tick(period + 1_000);
        assert_eq!(
            env.call_bufs(ren, 4, &[], &[], &a_u, &b_u, &[]).result,
            ResultCode::SUCCESS
        );
        assert_eq!(sink.submits.load(Ordering::Relaxed), 2);

        // Phase preservation: signal_due_events slightly late (+1.5 periods) aligns due_tick on exact grid.
        let first_due = env.state.lock().unwrap().next_event_tick().unwrap();
        let late_now = first_due + period + (period / 2);
        env.state
            .lock()
            .unwrap()
            .signal_due_events(late_now, &mut env.kernel);
        let next_due = env.state.lock().unwrap().next_event_tick().unwrap();
        assert_eq!(next_due, first_due + period * 2);
    }
}
