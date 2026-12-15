//! Declarative controller style and multi-player input configuration contracts (Layer 1).
//!
//! Pure `#![forbid(unsafe_code)]` types and static metadata tables consumed by frontends, CLI,
//! and Horizon OS HID configuration without dynamic dispatch or game-specific branches.

use std::error::Error;
use std::fmt;
use std::str::FromStr;

/// Maximum number of Horizon OS player Npad slots (`Player1..=Player8`).
pub const MAX_PLAYER_SLOTS: usize = 8;
/// Default analog stick deadzone percentage (`15%`).
pub const DEFAULT_DEADZONE_PERCENT: u8 = 15;
/// Maximum allowed analog stick deadzone percentage (`100%`).
pub const MAX_DEADZONE_PERCENT: u8 = 100;
/// Default analog stick range scaling percentage (`100%`).
pub const DEFAULT_RANGE_PERCENT: u8 = 100;
/// Minimum allowed analog stick range scaling percentage (`1%`).
pub const MIN_RANGE_PERCENT: u8 = 1;
/// Maximum allowed analog stick range scaling percentage (`200%`).
pub const MAX_RANGE_PERCENT: u8 = 200;

/// Closed error enum for declarative input and controller configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputConfigError {
    /// Failed to parse a [`ControllerStyle`] token.
    InvalidStyleToken(String),
    /// Analog deadzone percentage exceeded [`MAX_DEADZONE_PERCENT`].
    InvalidDeadzonePercent {
        /// Zero-based player slot index (`0..MAX_PLAYER_SLOTS`).
        player: usize,
        /// Rejected percentage value.
        value: u8,
    },
    /// Analog range percentage fell outside `[MIN_RANGE_PERCENT, MAX_RANGE_PERCENT]`.
    InvalidRangePercent {
        /// Zero-based player slot index (`0..MAX_PLAYER_SLOTS`).
        player: usize,
        /// Rejected percentage value.
        value: u8,
    },
}

impl fmt::Display for InputConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStyleToken(token) => write!(f, "invalid controller style token `{token}`"),
            Self::InvalidDeadzonePercent { player, value } => write!(
                f,
                "player {} deadzone percent {value}% exceeds maximum {MAX_DEADZONE_PERCENT}%",
                player.saturating_add(1)
            ),
            Self::InvalidRangePercent { player, value } => write!(
                f,
                "player {} range percent {value}% outside {MIN_RANGE_PERCENT}..={MAX_RANGE_PERCENT}%",
                player.saturating_add(1)
            ),
        }
    }
}

impl Error for InputConfigError {}

/// Supported Horizon OS Npad controller styles.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControllerStyle {
    /// Nintendo Switch Pro Controller (`NpadStyleSet::Fullkey = 0x01`).
    #[default]
    ProController,
    /// Dual Joy-Con pair (`NpadStyleSet::JoyDual = 0x04`).
    DualJoycon,
    /// Single Left Joy-Con (`NpadStyleSet::JoyLeft = 0x08`).
    LeftJoycon,
    /// Single Right Joy-Con (`NpadStyleSet::JoyRight = 0x10`).
    RightJoycon,
    /// Handheld attached Joy-Cons (`NpadStyleSet::Handheld = 0x02`).
    Handheld,
    /// Nintendo `GameCube` controller (`NpadStyleSet::Gc = 0x20`).
    GameCube,
}

/// Static declarative metadata describing a [`ControllerStyle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControllerStyleSpec {
    /// Enum variant this specification describes.
    pub style: ControllerStyle,
    /// Canonical lowercase CLI/config token.
    pub id: &'static str,
    /// Human-readable UI label.
    pub label: &'static str,
    /// Horizon OS `nn::hid::NpadStyleSet` bitmask for this style.
    pub npad_style_bit: u32,
    /// Whether this controller style exposes `SixAxis` IMU sensors.
    pub supports_motion: bool,
    /// Whether this controller style supports rumble / HD rumble.
    pub supports_vibration: bool,
    /// Whether this controller style is a single sideways Joy-Con.
    pub is_single_joycon: bool,
}

const SPEC_PRO: ControllerStyleSpec = ControllerStyleSpec {
    style: ControllerStyle::ProController,
    id: "pro",
    label: "Pro Controller",
    npad_style_bit: 0x01,
    supports_motion: true,
    supports_vibration: true,
    is_single_joycon: false,
};

const SPEC_DUAL_JOYCON: ControllerStyleSpec = ControllerStyleSpec {
    style: ControllerStyle::DualJoycon,
    id: "dual-joycon",
    label: "Dual Joy-Con",
    npad_style_bit: 1u32 << 2,
    supports_motion: true,
    supports_vibration: true,
    is_single_joycon: false,
};

const SPEC_LEFT_JOYCON: ControllerStyleSpec = ControllerStyleSpec {
    style: ControllerStyle::LeftJoycon,
    id: "left-joycon",
    label: "Left Joy-Con",
    npad_style_bit: 1u32 << 3,
    supports_motion: true,
    supports_vibration: true,
    is_single_joycon: true,
};

const SPEC_RIGHT_JOYCON: ControllerStyleSpec = ControllerStyleSpec {
    style: ControllerStyle::RightJoycon,
    id: "right-joycon",
    label: "Right Joy-Con",
    npad_style_bit: 1u32 << 4,
    supports_motion: true,
    supports_vibration: true,
    is_single_joycon: true,
};

const SPEC_HANDHELD: ControllerStyleSpec = ControllerStyleSpec {
    style: ControllerStyle::Handheld,
    id: "handheld",
    label: "Handheld",
    npad_style_bit: 1u32 << 1,
    supports_motion: true,
    supports_vibration: true,
    is_single_joycon: false,
};

const SPEC_GAMECUBE: ControllerStyleSpec = ControllerStyleSpec {
    style: ControllerStyle::GameCube,
    id: "gamecube",
    label: "GameCube Controller",
    npad_style_bit: 1u32 << 5,
    supports_motion: false,
    supports_vibration: true,
    is_single_joycon: false,
};

impl ControllerStyle {
    /// All supported controller styles in deterministic presentation order.
    pub const ALL: [Self; 6] = [
        Self::ProController,
        Self::DualJoycon,
        Self::LeftJoycon,
        Self::RightJoycon,
        Self::Handheld,
        Self::GameCube,
    ];

    /// Static declarative specification table aligned 1:1 with [`Self::ALL`].
    pub const SPECS: &'static [ControllerStyleSpec] = &[
        SPEC_PRO,
        SPEC_DUAL_JOYCON,
        SPEC_LEFT_JOYCON,
        SPEC_RIGHT_JOYCON,
        SPEC_HANDHELD,
        SPEC_GAMECUBE,
    ];

    /// Returns the static [`ControllerStyleSpec`] for this style.
    #[must_use]
    pub const fn spec(self) -> &'static ControllerStyleSpec {
        match self {
            Self::ProController => &SPEC_PRO,
            Self::DualJoycon => &SPEC_DUAL_JOYCON,
            Self::LeftJoycon => &SPEC_LEFT_JOYCON,
            Self::RightJoycon => &SPEC_RIGHT_JOYCON,
            Self::Handheld => &SPEC_HANDHELD,
            Self::GameCube => &SPEC_GAMECUBE,
        }
    }

    /// Returns the canonical lowercase CLI/config token for this style.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.spec().id
    }
}

impl fmt::Display for ControllerStyle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ControllerStyle {
    type Err = InputConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        for spec in Self::SPECS {
            if trimmed.eq_ignore_ascii_case(spec.id) {
                return Ok(spec.style);
            }
        }
        Err(InputConfigError::InvalidStyleToken(s.to_owned()))
    }
}

/// Per-player controller configuration for one of the 8 Horizon OS player slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlayerControllerConfig {
    /// Whether this player slot is connected.
    pub connected: bool,
    /// Active controller style for this player slot.
    pub style: ControllerStyle,
    /// Whether rumble / HD rumble is enabled for this player.
    pub vibration_enabled: bool,
    /// Whether `SixAxis` motion sensing is enabled for this player.
    pub motion_enabled: bool,
    /// Analog stick inner deadzone percentage (`0..=100`).
    pub deadzone_percent: u8,
    /// Analog stick range scaling percentage (`1..=200`).
    pub range_percent: u8,
}

impl Default for PlayerControllerConfig {
    fn default() -> Self {
        Self {
            connected: false,
            style: ControllerStyle::ProController,
            vibration_enabled: true,
            motion_enabled: true,
            deadzone_percent: DEFAULT_DEADZONE_PERCENT,
            range_percent: DEFAULT_RANGE_PERCENT,
        }
    }
}

impl PlayerControllerConfig {
    /// Validates `deadzone_percent` (`<= 100`) and `range_percent` (`1..=200`).
    ///
    /// # Errors
    /// Returns [`InputConfigError::InvalidDeadzonePercent`] or
    /// [`InputConfigError::InvalidRangePercent`] on out-of-range values.
    pub const fn validate(&self) -> Result<(), InputConfigError> {
        (*self).validate_for_player(0)
    }

    const fn validate_for_player(self, player: usize) -> Result<(), InputConfigError> {
        if self.deadzone_percent > MAX_DEADZONE_PERCENT {
            return Err(InputConfigError::InvalidDeadzonePercent {
                player,
                value: self.deadzone_percent,
            });
        }
        if self.range_percent < MIN_RANGE_PERCENT || self.range_percent > MAX_RANGE_PERCENT {
            return Err(InputConfigError::InvalidRangePercent {
                player,
                value: self.range_percent,
            });
        }
        Ok(())
    }
}

/// Complete 8-player declarative input configuration for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputConfig {
    /// Per-player controller configurations (`players[0]` = Player 1 .. `players[7]` = Player 8).
    pub players: [PlayerControllerConfig; MAX_PLAYER_SLOTS],
}

impl Default for InputConfig {
    fn default() -> Self {
        let mut players = [PlayerControllerConfig::default(); MAX_PLAYER_SLOTS];
        players[0].connected = true;
        players[0].style = ControllerStyle::ProController;
        Self { players }
    }
}

impl InputConfig {
    /// Validates all 8 player configurations fail-closed.
    ///
    /// # Errors
    /// Returns the first [`InputConfigError`] encountered with its zero-based player index.
    pub fn validate(&self) -> Result<(), InputConfigError> {
        for (idx, player) in self.players.iter().enumerate() {
            player.validate_for_player(idx)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controller_style_specs_roundtrip_and_bits() {
        assert_eq!(ControllerStyle::ALL.len(), ControllerStyle::SPECS.len());
        let mut seen_bits = 0u32;
        for (idx, &style) in ControllerStyle::ALL.iter().enumerate() {
            let spec = style.spec();
            assert_eq!(spec, &ControllerStyle::SPECS[idx]);
            assert_eq!(spec.style, style);
            assert_eq!(style.as_str(), spec.id);
            assert_eq!(style.to_string(), spec.id);
            assert_ne!(spec.label, "");
            assert_eq!(spec.npad_style_bit.count_ones(), 1);
            assert_eq!(seen_bits & spec.npad_style_bit, 0);
            seen_bits |= spec.npad_style_bit;

            let parsed: ControllerStyle = spec.id.parse().expect("parse canonical id");
            assert_eq!(parsed, style);
            let upper: ControllerStyle = spec.id.to_ascii_uppercase().parse().expect("parse upper");
            assert_eq!(upper, style);
        }

        assert_eq!(seen_bits, 0x3F);
        assert!(ControllerStyle::LeftJoycon.spec().is_single_joycon);
        assert!(ControllerStyle::RightJoycon.spec().is_single_joycon);
        assert!(!ControllerStyle::ProController.spec().is_single_joycon);
        assert!(!ControllerStyle::DualJoycon.spec().is_single_joycon);
        assert!(!ControllerStyle::Handheld.spec().is_single_joycon);
        assert!(!ControllerStyle::GameCube.spec().is_single_joycon);
        assert!(!ControllerStyle::GameCube.spec().supports_motion);
        assert!(ControllerStyle::ProController.spec().supports_motion);
        assert!(ControllerStyle::GameCube.spec().supports_vibration);

        assert_eq!(
            "unknown-pad".parse::<ControllerStyle>(),
            Err(InputConfigError::InvalidStyleToken(
                "unknown-pad".to_owned()
            ))
        );
    }

    #[test]
    fn default_input_config_and_validation_boundaries() {
        let cfg = InputConfig::default();
        assert!(cfg.players[0].connected);
        assert_eq!(cfg.players[0].style, ControllerStyle::ProController);
        for slot in &cfg.players[1..] {
            assert!(!slot.connected);
            assert_eq!(slot.style, ControllerStyle::ProController);
        }
        assert_eq!(cfg.validate(), Ok(()));

        // Exact boundaries pass
        let boundary = PlayerControllerConfig {
            deadzone_percent: 100,
            range_percent: 1,
            ..PlayerControllerConfig::default()
        };
        assert_eq!(boundary.validate(), Ok(()));
        let boundary_hi = PlayerControllerConfig {
            deadzone_percent: 0,
            range_percent: 200,
            ..PlayerControllerConfig::default()
        };
        assert_eq!(boundary_hi.validate(), Ok(()));

        // Out-of-range values fail closed with exact player index
        let mut bad_dz = InputConfig::default();
        bad_dz.players[3].deadzone_percent = 101;
        assert_eq!(
            bad_dz.players[3].validate(),
            Err(InputConfigError::InvalidDeadzonePercent {
                player: 0,
                value: 101,
            })
        );
        assert_eq!(
            bad_dz.validate(),
            Err(InputConfigError::InvalidDeadzonePercent {
                player: 3,
                value: 101,
            })
        );

        let mut bad_range_lo = InputConfig::default();
        bad_range_lo.players[5].range_percent = 0;
        assert_eq!(
            bad_range_lo.validate(),
            Err(InputConfigError::InvalidRangePercent {
                player: 5,
                value: 0,
            })
        );

        let mut bad_range_hi = InputConfig::default();
        bad_range_hi.players[7].range_percent = 201;
        assert_eq!(
            bad_range_hi.validate(),
            Err(InputConfigError::InvalidRangePercent {
                player: 7,
                value: 201,
            })
        );
    }

    #[test]
    fn error_display_is_non_empty() {
        let errs = [
            InputConfigError::InvalidStyleToken("bad".to_owned()),
            InputConfigError::InvalidDeadzonePercent {
                player: 0,
                value: 101,
            },
            InputConfigError::InvalidRangePercent {
                player: 2,
                value: 0,
            },
        ];
        for err in errs {
            assert_ne!(err.to_string(), "");
        }
    }
}
