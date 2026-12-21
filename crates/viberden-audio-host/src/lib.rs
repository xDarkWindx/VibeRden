//! Layer 2 host audio output backend (`viberden-audio-host`).
//!
//! Provides a lock-free/non-blocking multi-stream 48 kHz stereo PCM mixer ([`HostAudioMixer`])
//! backed by Windows WASAPI shared mode (`#[cfg(windows)]`) with automatic silent fallback when
//! running headless or when no audio endpoint is available.

mod mixer;
#[cfg(windows)]
mod wasapi;

use std::sync::Arc;

pub use mixer::{HOST_CHANNELS, HOST_SAMPLE_RATE, HostAudioDiagnostics, HostAudioMixer};

/// Active host audio backend selected at session startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostAudioBackendKind {
    /// Windows WASAPI shared-mode event-driven playback.
    Wasapi,
    /// Silent fallback (explicitly disabled, non-Windows host, or endpoint init failure).
    Null,
}

impl HostAudioBackendKind {
    /// Short lowercase identifier for session logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wasapi => "wasapi",
            Self::Null => "null",
        }
    }
}

/// Live host audio output session owning the shared [`HostAudioMixer`] and optional WASAPI thread.
#[derive(Debug)]
pub struct HostAudioOutput {
    mixer: Arc<HostAudioMixer>,
    backend: HostAudioBackendKind,
    init_note: Option<String>,
    #[cfg(windows)]
    _wasapi: Option<wasapi::WasapiThread>,
}

impl HostAudioOutput {
    /// Opens real-time host audio playback (WASAPI on Windows), falling back cleanly to a silent
    /// null sink if device initialization fails so emulation never aborts on missing audio hardware.
    #[must_use]
    pub fn open_default() -> Self {
        let mixer = Arc::new(HostAudioMixer::new());
        #[cfg(windows)]
        {
            match wasapi::WasapiThread::spawn(Arc::clone(&mixer)) {
                Ok(thread) => Self {
                    mixer,
                    backend: HostAudioBackendKind::Wasapi,
                    init_note: None,
                    _wasapi: Some(thread),
                },
                Err(err) => Self {
                    mixer,
                    backend: HostAudioBackendKind::Null,
                    init_note: Some(err),
                    _wasapi: None,
                },
            }
        }
        #[cfg(not(windows))]
        {
            Self {
                mixer,
                backend: HostAudioBackendKind::Null,
                init_note: Some(String::from("non-windows host")),
            }
        }
    }

    /// Creates a silent null output (used for headless benchmarks and automated verification).
    #[must_use]
    pub fn open_null() -> Self {
        Self {
            mixer: Arc::new(HostAudioMixer::new()),
            backend: HostAudioBackendKind::Null,
            init_note: None,
            #[cfg(windows)]
            _wasapi: None,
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

    /// Returns an optional diagnostic reason when WASAPI fell back to `null`.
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
    use super::{HOST_SAMPLE_RATE, HostAudioBackendKind, HostAudioOutput};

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
        }
    }
}
