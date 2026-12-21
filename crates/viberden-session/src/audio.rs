//! Declarative audio output settings (Layer 1, `#![forbid(unsafe_code)]`).

use std::fmt;
use std::str::FromStr;

/// Default audio output device sentinel (uses the OS default console render endpoint).
pub const DEFAULT_AUDIO_DEVICE_ID: &str = "auto";
/// Default master volume percentage (`100%`).
pub const DEFAULT_AUDIO_VOLUME_PERCENT: u16 = 100;
/// Maximum permitted master volume percentage (`200%`).
pub const MAX_AUDIO_VOLUME_PERCENT: u16 = 200;
/// Maximum byte length accepted for a persisted host audio device ID (`512`).
pub const MAX_AUDIO_DEVICE_ID_BYTES: usize = 512;

/// Declarative host audio output backend mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum AudioBackendMode {
    /// Enable Windows WASAPI when presenting interactively, silent/off in headless runs.
    #[default]
    Auto,
    /// Explicitly request Windows WASAPI shared-mode playback.
    Wasapi,
    /// Disable host audio output completely.
    Off,
}

impl AudioBackendMode {
    /// All modes in UI display order.
    pub const ALL: [Self; 3] = [Self::Auto, Self::Wasapi, Self::Off];

    /// Canonical lowercase key stored in `viberden-runtime.cfg` and passed to `--audio`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wasapi => "wasapi",
            Self::Off => "off",
        }
    }

    /// Human-readable Portuguese UI label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Automático (WASAPI)",
            Self::Wasapi => "WASAPI (Windows)",
            Self::Off => "Desligado",
        }
    }
}

impl fmt::Display for AudioBackendMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AudioBackendMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "wasapi" => Ok(Self::Wasapi),
            "off" | "disabled" | "none" => Ok(Self::Off),
            other => Err(format!("unknown audio_backend `{other}`")),
        }
    }
}

/// Persisted host audio configuration shared between `viberden-gui` and `viberden-cli`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioConfig {
    /// Selected host audio backend mode.
    pub backend: AudioBackendMode,
    /// OS endpoint identifier, or `"auto"` for the Windows default output device.
    pub device_id: String,
    /// Master volume percentage (`0..=200`).
    pub volume_percent: u16,
    /// Master mute toggle (`true` silences playback without changing `volume_percent`).
    pub muted: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            backend: AudioBackendMode::Auto,
            device_id: String::from(DEFAULT_AUDIO_DEVICE_ID),
            volume_percent: DEFAULT_AUDIO_VOLUME_PERCENT,
            muted: false,
        }
    }
}

impl AudioConfig {
    /// Validates bounds and rejects control characters in `device_id`.
    pub fn validate(&self) -> Result<(), String> {
        if self.volume_percent > MAX_AUDIO_VOLUME_PERCENT {
            return Err(format!(
                "audio_volume_percent {} exceeds maximum {}",
                self.volume_percent, MAX_AUDIO_VOLUME_PERCENT
            ));
        }
        if self.device_id.len() > MAX_AUDIO_DEVICE_ID_BYTES {
            return Err(format!(
                "audio_device exceeds {MAX_AUDIO_DEVICE_ID_BYTES} bytes"
            ));
        }
        if self.device_id.chars().any(char::is_control) {
            return Err(String::from("audio_device contains control characters"));
        }
        Ok(())
    }

    /// Returns the explicit endpoint ID, or `None` when set to `"auto"` or blank.
    #[must_use]
    pub fn explicit_device_id(&self) -> Option<&str> {
        let trimmed = self.device_id.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(DEFAULT_AUDIO_DEVICE_ID) {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Computes linear master gain (`0.0..=2.0`) honoring `muted` and clamping `volume_percent`.
    #[must_use]
    pub fn effective_gain(&self) -> f32 {
        if self.muted {
            0.0
        } else {
            f32::from(self.volume_percent.min(MAX_AUDIO_VOLUME_PERCENT)) / 100.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_config_defaults_validation_and_gain() {
        let def = AudioConfig::default();
        assert_eq!(def.backend, AudioBackendMode::Auto);
        assert_eq!(def.explicit_device_id(), None);
        assert!((def.effective_gain() - 1.0).abs() < 0.001);
        assert!(def.validate().is_ok());

        let muted = AudioConfig {
            volume_percent: 150,
            muted: true,
            ..AudioConfig::default()
        };
        assert_eq!(muted.effective_gain(), 0.0);

        let over = AudioConfig {
            volume_percent: MAX_AUDIO_VOLUME_PERCENT + 1,
            ..AudioConfig::default()
        };
        assert!(over.validate().is_err());

        let ctrl = AudioConfig {
            device_id: String::from("dev\nid"),
            ..AudioConfig::default()
        };
        assert!(ctrl.validate().is_err());
    }
}
