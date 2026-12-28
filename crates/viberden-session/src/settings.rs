//! Persisted runtime display, locale, GPU filter, and host storage settings (Layer 1).

use std::fmt::Write as _;
use std::str::FromStr;

use viberden_policy::PresentFilterMode;

use crate::audio::{AudioBackendMode, AudioConfig, DEFAULT_AUDIO_DEVICE_ID};
use crate::display::{
    AspectRatioMode, DisplayConfig, DockedMode, FullscreenMode, PresentAaMode, ResolutionScale,
    SystemLanguage, SystemLocaleConfig, SystemRegion, VSyncMode,
};
use crate::input::ControllerStyle;

/// Maximum serialized byte size for `viberden-runtime.cfg` (`64 KiB`).
pub const MAX_RUNTIME_SETTINGS_BYTES: usize = 65_536;

/// Runtime display, system locale, GPU selection, and storage root settings.
///
/// Persisted in `<user_root>/config/viberden-runtime.cfg` and shared between `viberden-gui`
/// and `viberden-cli`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RuntimeSettings {
    /// Declarative presentation filter, AA, FSR sharpness, `VSync`, aspect ratio, fullscreen, and speed limiter.
    pub display: DisplayConfig,
    /// Declarative host audio backend, endpoint device ID, master volume, and mute state.
    pub audio: AudioConfig,
    /// Declarative console mode (`Docked`/`Handheld`), language, region, and time zone.
    pub locale: SystemLocaleConfig,
    /// Declarative Player 1 Horizon OS controller style (`--controller`).
    pub controller: ControllerStyle,
    /// Optional GPU device substring filter (`""` = Auto).
    pub gpu_filter: String,
    /// Optional host NAND directory (`--nand-dir`).
    pub nand_dir: Option<String>,
    /// Optional host save-data directory (`--save-dir`).
    pub save_dir: Option<String>,
    /// Optional host mod-load root directory (`--mod-dir`, omitted for `.nro`).
    pub mod_dir: Option<String>,
    /// Optional host folder of the pipelines and shaders kept between runs (`--cache-dir`).
    pub cache_dir: Option<String>,
    /// Optional host shared-font / firmware directory (`--shared-font-dir`).
    pub shared_font_dir: Option<String>,
    /// Mod folder names under `<mod_dir>/<TITLE_ID>/` that must not load (`--disable-mod`).
    pub disabled_mods: Vec<String>,
}

impl RuntimeSettings {
    /// Serializes settings into a deterministic `key=value` text format.
    #[must_use]
    pub fn to_kv_string(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "present_filter={}",
            self.display.present_filter.as_str()
        );
        let _ = writeln!(out, "present_aa={}", self.display.present_aa.as_str());
        let _ = writeln!(
            out,
            "resolution_scale={}",
            self.display.resolution_scale.as_str()
        );
        let _ = writeln!(out, "fsr_sharpness={}", self.display.fsr_sharpness_percent);
        let _ = writeln!(out, "vsync={}", self.display.vsync.as_str());
        let _ = writeln!(out, "aspect_ratio={}", self.display.aspect_ratio.as_str());
        let _ = writeln!(out, "fullscreen={}", self.display.fullscreen.as_str());
        let _ = writeln!(
            out,
            "speed_limit_enabled={}",
            self.display.speed_limiter.enabled
        );
        let _ = writeln!(
            out,
            "speed_limit_percent={}",
            self.display.speed_limiter.limit_percent
        );
        let _ = writeln!(out, "audio_backend={}", self.audio.backend.as_str());
        let dev = self.audio.device_id.trim();
        let _ = writeln!(
            out,
            "audio_device={}",
            if dev.is_empty() {
                DEFAULT_AUDIO_DEVICE_ID
            } else {
                dev
            }
        );
        let _ = writeln!(out, "audio_volume_percent={}", self.audio.volume_percent);
        let _ = writeln!(out, "audio_muted={}", self.audio.muted);
        let _ = writeln!(out, "docked_mode={}", self.locale.docked_mode.as_str());
        let _ = writeln!(out, "language={}", self.locale.language.as_str());
        let _ = writeln!(out, "region={}", self.locale.region.as_str());
        let _ = writeln!(out, "time_zone={}", self.locale.time_zone);
        let _ = writeln!(out, "profile_name={}", self.locale.profile_name);
        let _ = writeln!(out, "controller={}", self.controller.as_str());
        let _ = writeln!(out, "gpu_filter={}", self.gpu_filter.trim());
        if let Some(ref d) = self.nand_dir {
            let _ = writeln!(out, "nand_dir={d}");
        }
        if let Some(ref d) = self.save_dir {
            let _ = writeln!(out, "save_dir={d}");
        }
        if let Some(ref d) = self.mod_dir {
            let _ = writeln!(out, "mod_dir={d}");
        }
        if let Some(ref d) = self.cache_dir {
            let _ = writeln!(out, "cache_dir={d}");
        }
        if let Some(ref d) = self.shared_font_dir {
            let _ = writeln!(out, "shared_font_dir={d}");
        }
        for name in &self.disabled_mods {
            let _ = writeln!(out, "disabled_mod={name}");
        }
        out
    }

    /// Validates display, locale, and string fields (rejecting control characters).
    pub fn validate(&self) -> Result<(), String> {
        self.display
            .validate()
            .map_err(|e| format!("invalid display config: {e}"))?;
        self.audio
            .validate()
            .map_err(|e| format!("invalid audio config: {e}"))?;
        self.locale
            .validate()
            .map_err(|e| format!("invalid locale config: {e}"))?;
        check_no_control_chars("time_zone", &self.locale.time_zone)?;
        check_no_control_chars("gpu_filter", &self.gpu_filter)?;
        if let Some(ref d) = self.nand_dir {
            check_no_control_chars("nand_dir", d)?;
        }
        if let Some(ref d) = self.save_dir {
            check_no_control_chars("save_dir", d)?;
        }
        if let Some(ref d) = self.mod_dir {
            check_no_control_chars("mod_dir", d)?;
        }
        if let Some(ref d) = self.cache_dir {
            check_no_control_chars("cache_dir", d)?;
        }
        if let Some(ref d) = self.shared_font_dir {
            check_no_control_chars("shared_font_dir", d)?;
        }
        for name in &self.disabled_mods {
            check_no_control_chars("disabled_mod", name)?;
        }
        Ok(())
    }

    /// Parses settings from a `key=value` string, failing closed on unknown keys, oversized input, or invalid values.
    pub fn from_kv_str(raw: &str) -> Result<Self, String> {
        let mut cfg = Self::default();
        cfg.apply_kv_overrides(raw)?;
        Ok(cfg)
    }

    /// Applies the keys present in `raw` over `self` (per-game overlays), with the same
    /// fail-closed rules as [`Self::from_kv_str`]; `disabled_mod` lines append.
    pub fn apply_kv_overrides(&mut self, raw: &str) -> Result<(), String> {
        if raw.len() > MAX_RUNTIME_SETTINGS_BYTES {
            return Err(format!(
                "settings payload exceeds {MAX_RUNTIME_SETTINGS_BYTES} bytes ({} bytes)",
                raw.len()
            ));
        }
        let cfg = self;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((key, val)) = trimmed.split_once('=') else {
                return Err(format!("malformed line `{trimmed}`"));
            };
            let val = val.trim();
            match key.trim() {
                "present_filter" => {
                    cfg.display.present_filter = PresentFilterMode::from_mode_name(val)
                        .ok_or_else(|| format!("invalid present_filter `{val}`"))?;
                }
                "present_aa" => {
                    cfg.display.present_aa = PresentAaMode::from_str(val)
                        .map_err(|e| format!("invalid present_aa: {e}"))?;
                }
                "resolution_scale" => {
                    cfg.display.resolution_scale = ResolutionScale::from_str(val)
                        .map_err(|e| format!("invalid resolution_scale: {e}"))?;
                }
                "fsr_sharpness" => {
                    cfg.display.fsr_sharpness_percent = val
                        .parse::<u8>()
                        .map_err(|_| format!("invalid fsr_sharpness `{val}`"))?;
                }
                "vsync" => {
                    cfg.display.vsync =
                        VSyncMode::from_str(val).map_err(|e| format!("invalid vsync: {e}"))?;
                }
                "aspect_ratio" => {
                    cfg.display.aspect_ratio = AspectRatioMode::from_str(val)
                        .map_err(|e| format!("invalid aspect_ratio: {e}"))?;
                }
                "fullscreen" => {
                    cfg.display.fullscreen = FullscreenMode::from_str(val)
                        .map_err(|e| format!("invalid fullscreen: {e}"))?;
                }
                "speed_limit_enabled" => {
                    cfg.display.speed_limiter.enabled = val
                        .parse::<bool>()
                        .map_err(|_| format!("invalid speed_limit_enabled `{val}`"))?;
                }
                "speed_limit_percent" => {
                    cfg.display.speed_limiter.limit_percent = val
                        .parse::<u16>()
                        .map_err(|_| format!("invalid speed_limit_percent `{val}`"))?;
                }
                "audio_backend" => {
                    cfg.audio.backend = AudioBackendMode::from_str(val)
                        .map_err(|e| format!("invalid audio_backend: {e}"))?;
                }
                "audio_device" => {
                    if val.is_empty() {
                        cfg.audio.device_id = String::from(DEFAULT_AUDIO_DEVICE_ID);
                    } else {
                        val.clone_into(&mut cfg.audio.device_id);
                    }
                }
                "audio_volume_percent" => {
                    cfg.audio.volume_percent = val
                        .parse::<u16>()
                        .map_err(|_| format!("invalid audio_volume_percent `{val}`"))?;
                }
                "audio_muted" => {
                    cfg.audio.muted = val
                        .parse::<bool>()
                        .map_err(|_| format!("invalid audio_muted `{val}`"))?;
                }
                "docked_mode" => {
                    cfg.locale.docked_mode = DockedMode::from_str(val)
                        .map_err(|e| format!("invalid docked_mode: {e}"))?;
                }
                "language" => {
                    cfg.locale.language = SystemLanguage::from_str(val)
                        .map_err(|e| format!("invalid language: {e}"))?;
                }
                "region" => {
                    cfg.locale.region =
                        SystemRegion::from_str(val).map_err(|e| format!("invalid region: {e}"))?;
                }
                "time_zone" => {
                    val.clone_into(&mut cfg.locale.time_zone);
                }
                "profile_name" => {
                    val.clone_into(&mut cfg.locale.profile_name);
                }
                "controller" => {
                    cfg.controller = ControllerStyle::from_str(val)
                        .map_err(|e| format!("invalid controller: {e}"))?;
                }
                "gpu_filter" => {
                    val.clone_into(&mut cfg.gpu_filter);
                }
                "nand_dir" => {
                    cfg.nand_dir = (!val.is_empty()).then(|| val.to_owned());
                }
                "save_dir" => {
                    cfg.save_dir = (!val.is_empty()).then(|| val.to_owned());
                }
                "mod_dir" => {
                    cfg.mod_dir = (!val.is_empty()).then(|| val.to_owned());
                }
                "cache_dir" => {
                    cfg.cache_dir = (!val.is_empty()).then(|| val.to_owned());
                }
                "shared_font_dir" => {
                    cfg.shared_font_dir = (!val.is_empty()).then(|| val.to_owned());
                }
                "disabled_mod" => {
                    if !val.is_empty() {
                        cfg.disabled_mods.push(val.to_owned());
                    }
                }
                other => return Err(format!("unknown key `{other}`")),
            }
        }
        cfg.validate()
    }

    /// Serializes only the per-game overridable keys (presentation, locale, controller, GPU),
    /// leaving host directories and mod toggles to their own owners.
    #[must_use]
    pub fn to_game_override_kv(&self) -> String {
        const HOST_KEYS: [&str; 7] = [
            "audio_device=",
            "nand_dir=",
            "save_dir=",
            "mod_dir=",
            "cache_dir=",
            "shared_font_dir=",
            "disabled_mod=",
        ];
        let mut out = String::new();
        for line in self.to_kv_string().lines() {
            if !HOST_KEYS.iter().any(|k| line.starts_with(k)) {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }

    /// Short human-readable console mode label for status bars.
    #[must_use]
    pub const fn docked_label(&self) -> &'static str {
        match self.locale.docked_mode {
            DockedMode::Docked => "Docked",
            DockedMode::Handheld => "Handheld",
        }
    }

    /// Concise filter + post-AA badge for status bars (e.g. `"FSR 1.0 (88%) + SMAA"`).
    #[must_use]
    pub fn format_filter_aa_badge(&self) -> String {
        let filter_part = if self.display.present_filter == PresentFilterMode::Fsr1 {
            format!("FSR 1.0 ({}%)", self.display.fsr_sharpness_percent)
        } else {
            String::from(self.display.present_filter.spec().display_name)
        };
        if self.display.present_aa == PresentAaMode::None {
            filter_part
        } else {
            format!(
                "{filter_part} + {}",
                self.display.present_aa.spec().display_name
            )
        }
    }
}

fn check_no_control_chars(field: &str, value: &str) -> Result<(), String> {
    if value.chars().any(char::is_control) {
        return Err(format!("{field} contains disallowed control characters"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use viberden_policy::PresentFilterMode;

    use super::{MAX_RUNTIME_SETTINGS_BYTES, RuntimeSettings};
    use crate::audio::AudioBackendMode;
    use crate::display::{
        AspectRatioMode, DockedMode, FullscreenMode, PresentAaMode, ResolutionScale,
        SystemLanguage, SystemRegion, VSyncMode,
    };
    use crate::input::ControllerStyle;

    #[test]
    fn runtime_settings_roundtrip_and_guards() {
        let mut rt = RuntimeSettings::default();
        assert_eq!(
            RuntimeSettings::from_kv_str("").unwrap(),
            RuntimeSettings::default()
        );
        rt.display.present_filter = PresentFilterMode::Fsr1;
        rt.display.present_aa = PresentAaMode::Smaa;
        rt.display.resolution_scale = ResolutionScale::Double;
        rt.display.fsr_sharpness_percent = 75;
        rt.display.vsync = VSyncMode::Mailbox;
        rt.display.aspect_ratio = AspectRatioMode::Force16x10;
        rt.display.fullscreen = FullscreenMode::BorderlessWindowed;
        rt.display.speed_limiter.enabled = false;
        rt.display.speed_limiter.limit_percent = 200;
        rt.audio.backend = AudioBackendMode::Wasapi;
        rt.audio.device_id = String::from("{0.0.0.00000000}.{test-audio-dev}");
        rt.audio.volume_percent = 135;
        rt.audio.muted = true;
        rt.locale.docked_mode = DockedMode::Handheld;
        rt.locale.language = SystemLanguage::Japanese;
        rt.locale.region = SystemRegion::Japan;
        rt.locale.time_zone = String::from("Asia/Tokyo");
        rt.controller = ControllerStyle::GameCube;
        rt.gpu_filter = String::from("AMD");
        rt.nand_dir = Some(String::from("C:/nand"));
        rt.save_dir = Some(String::from("C:/saves"));
        rt.mod_dir = Some(String::from("C:/mods"));
        rt.cache_dir = Some(String::from("D:/cache"));
        rt.shared_font_dir = Some(String::from("C:/fonts"));

        let kv = rt.to_kv_string();
        assert_eq!(RuntimeSettings::from_kv_str(&kv).unwrap(), rt);
        assert_eq!(rt.docked_label(), "Handheld");
        assert_eq!(rt.format_filter_aa_badge(), "FSR 1.0 (75%) + SMAA");

        assert!(RuntimeSettings::from_kv_str("unknown_key=1\n").is_err());
        let oversized = format!("gpu_filter={}", "A".repeat(MAX_RUNTIME_SETTINGS_BYTES));
        assert!(RuntimeSettings::from_kv_str(&oversized).is_err());
        let bad_ctrl = RuntimeSettings {
            gpu_filter: String::from("AMD\nRX"),
            ..RuntimeSettings::default()
        };
        assert!(bad_ctrl.validate().is_err());
    }
}
