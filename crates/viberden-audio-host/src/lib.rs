//! Layer 2 host audio output backend (`viberden-audio-host`).
//!
//! Provides a lock-free/non-blocking multi-stream 48 kHz stereo PCM mixer ([`HostAudioMixer`])
//! backed by Windows WASAPI shared mode (`#[cfg(windows)]`) with device enumeration, optional
//! explicit endpoint selection, master volume/mute gain, and automatic silent fallback when
//! running headless or when no audio endpoint is available.

#[cfg(target_os = "android")]
mod aaudio;
mod mixer;
#[cfg(windows)]
mod wasapi;

use std::sync::Arc;

pub use mixer::{HOST_CHANNELS, HOST_SAMPLE_RATE, HostAudioDiagnostics, HostAudioMixer};

/// Maximum supported master volume percentage (`200%`).
pub const MAX_MASTER_VOLUME_PERCENT: u16 = 200;

/// Active host audio backend selected at session startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostAudioBackendKind {
    /// Windows WASAPI shared-mode event-driven playback.
    Wasapi,
    /// Android `AAudio` playback.
    AAudio,
    /// Silent fallback (explicitly disabled, unsupported host, or endpoint init failure).
    Null,
}

impl HostAudioBackendKind {
    /// Short lowercase identifier for session logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wasapi => "wasapi",
            Self::AAudio => "aaudio",
            Self::Null => "null",
        }
    }
}

/// Active host audio output endpoint discovered by the OS backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioOutputDevice {
    /// Stable OS endpoint identifier (WASAPI `IMMDevice::GetId`).
    pub id: String,
    /// Human-readable device name (`PKEY_Device_FriendlyName`).
    pub name: String,
    /// `true` when this endpoint is currently the system default console render device.
    pub is_default: bool,
}

/// Startup configuration for [`HostAudioOutput`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostAudioConfig {
    /// Optional explicit WASAPI endpoint ID (`None` or `"auto"` uses the Windows default endpoint).
    pub device_id: Option<String>,
    /// Master volume percentage (`0..=200`, clamped).
    pub volume_percent: u16,
    /// When `true`, forces output gain to `0.0` while keeping the stream active.
    pub muted: bool,
}

impl Default for HostAudioConfig {
    fn default() -> Self {
        Self {
            device_id: None,
            volume_percent: 100,
            muted: false,
        }
    }
}

impl HostAudioConfig {
    /// Computes the linear master gain factor (`0.0..=2.0`) for [`HostAudioMixer`].
    #[must_use]
    pub fn effective_gain(&self) -> f32 {
        if self.muted {
            0.0
        } else {
            f32::from(self.volume_percent.min(MAX_MASTER_VOLUME_PERCENT)) / 100.0
        }
    }

    /// Returns the normalized explicit device ID, or `None` for automatic default endpoint selection.
    #[must_use]
    pub fn explicit_device_id(&self) -> Option<&str> {
        self.device_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty() && !id.eq_ignore_ascii_case("auto"))
    }
}

/// Enumerates all active audio output endpoints on the host (default endpoint sorted first).
#[must_use]
pub fn enumerate_output_devices() -> Vec<AudioOutputDevice> {
    #[cfg(windows)]
    {
        wasapi::enumerate_output_devices()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Live host audio output session owning the shared [`HostAudioMixer`] and optional WASAPI thread.
#[derive(Debug)]
pub struct HostAudioOutput {
    mixer: Arc<HostAudioMixer>,
    backend: HostAudioBackendKind,
    device_name: Option<String>,
    init_note: Option<String>,
    #[cfg(windows)]
    _wasapi: Option<wasapi::WasapiThread>,
    #[cfg(target_os = "android")]
    _aaudio: Option<aaudio::AAudioThread>,
}

impl HostAudioOutput {
    /// Opens real-time host audio playback on the default endpoint with `100%` volume.
    #[must_use]
    pub fn open_default() -> Self {
        Self::open_with_config(&HostAudioConfig::default())
    }

    /// Opens real-time host audio playback using `config`, falling back cleanly to the default
    /// endpoint if a requested device is unavailable, or to a silent null sink if no endpoint
    /// can be opened.
    #[must_use]
    pub fn open_with_config(config: &HostAudioConfig) -> Self {
        let mixer = Arc::new(HostAudioMixer::new());
        mixer.set_master_volume(config.effective_gain());
        #[cfg(windows)]
        {
            let requested = config.explicit_device_id().map(str::to_owned);
            match wasapi::WasapiThread::spawn(Arc::clone(&mixer), requested) {
                Ok((thread, info)) => Self {
                    mixer,
                    backend: HostAudioBackendKind::Wasapi,
                    device_name: info.device_name,
                    init_note: info.fallback_note,
                    _wasapi: Some(thread),
                },
                Err(err) => Self {
                    mixer,
                    backend: HostAudioBackendKind::Null,
                    device_name: None,
                    init_note: Some(err),
                    _wasapi: None,
                },
            }
        }
        #[cfg(target_os = "android")]
        {
            let (backend, init_note, thread) = match aaudio::AAudioThread::spawn(Arc::clone(&mixer))
            {
                Ok(thread) => (HostAudioBackendKind::AAudio, None, Some(thread)),
                Err(why) => (HostAudioBackendKind::Null, Some(why), None),
            };
            Self {
                mixer,
                backend,
                device_name: None,
                init_note,
                _aaudio: thread,
            }
        }
        #[cfg(not(any(windows, target_os = "android")))]
        {
            Self {
                mixer,
                backend: HostAudioBackendKind::Null,
                device_name: None,
                init_note: Some(String::from("non-windows host")),
            }
        }
    }

    /// Creates a silent null output (used for headless benchmarks and automated verification).
    #[must_use]
    pub fn open_null() -> Self {
        Self::open_null_with_config(&HostAudioConfig::default())
    }

    /// Creates a silent null output applying master volume/mute settings from `config`.
    #[must_use]
    pub fn open_null_with_config(config: &HostAudioConfig) -> Self {
        let mixer = Arc::new(HostAudioMixer::new());
        mixer.set_master_volume(config.effective_gain());
        Self {
            mixer,
            backend: HostAudioBackendKind::Null,
            device_name: None,
            init_note: None,
            #[cfg(windows)]
            _wasapi: None,
            #[cfg(target_os = "android")]
            _aaudio: None,
        }
    }

    /// Returns the shared [`HostAudioMixer`] handle for guest audio services.
    #[must_use]
    pub fn mixer(&self) -> Arc<HostAudioMixer> {
        Arc::clone(&self.mixer)
    }

    /// Returns which backend is active (`wasapi` vs `null`).
    #[must_use]
    pub const fn backend(&self) -> HostAudioBackendKind {
        self.backend
    }

    /// Returns the human-readable name of the active host output device, if known.
    #[must_use]
    pub fn active_device_name(&self) -> Option<&str> {
        self.device_name.as_deref()
    }

    /// Returns an optional diagnostic reason when WASAPI fell back to default or `null`.
    #[must_use]
    pub fn init_note(&self) -> Option<&str> {
        self.init_note.as_deref()
    }

    /// Returns a snapshot of mixer telemetry counters.
    #[must_use]
    pub fn diagnostics(&self) -> HostAudioDiagnostics {
        self.mixer.diagnostics()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HOST_SAMPLE_RATE, HostAudioBackendKind, HostAudioConfig, HostAudioOutput,
        enumerate_output_devices,
    };

    #[test]
    fn open_default_and_null_lifecycle() {
        let null_out = HostAudioOutput::open_null();
        assert_eq!(null_out.backend(), HostAudioBackendKind::Null);

        let default_out = HostAudioOutput::open_default();
        let silence = vec![0_i16; 960 * 2];
        default_out
            .mixer()
            .push_pcm_i16(1, HOST_SAMPLE_RATE, 2, 1.0, &silence);
        if default_out.backend() == HostAudioBackendKind::Wasapi {
            std::thread::sleep(std::time::Duration::from_millis(45));
            assert!(
                default_out.diagnostics().rendered_frames > 0,
                "WASAPI thread should pump frames cleanly"
            );
            assert!(
                default_out.active_device_name().is_some(),
                "active WASAPI endpoint should expose its friendly name"
            );
        }
    }

    #[test]
    fn config_gain_and_missing_device_falls_back_gracefully() {
        let cfg = HostAudioConfig {
            device_id: Some(String::from("auto")),
            volume_percent: 150,
            muted: false,
        };
        assert_eq!(cfg.explicit_device_id(), None);
        assert!((cfg.effective_gain() - 1.5).abs() < 0.001);

        let muted = HostAudioConfig { muted: true, ..cfg };
        assert_eq!(muted.effective_gain(), 0.0);

        let devices = enumerate_output_devices();
        let fallback_out = HostAudioOutput::open_with_config(&HostAudioConfig {
            device_id: Some(String::from("{0.0.0.00000000}.{nonexistent-device-id}")),
            volume_percent: 80,
            muted: false,
        });
        if !devices.is_empty() {
            assert_eq!(fallback_out.backend(), HostAudioBackendKind::Wasapi);
            assert!(fallback_out.init_note().is_some());
        }
    }
}
