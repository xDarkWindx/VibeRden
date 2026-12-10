//! Value-based guest input commands with explicit duration units and bounded analog sticks (§11.1).
//!
//! Avoids ambiguous untyped hold durations (`Frames` vs `Milliseconds`) and floating-point NaN
//! payloads on analog sticks.

use std::fmt;

/// Maximum supported HOS controller slots (`0..MAX_PLAYERS`).
pub const MAX_PLAYERS: u8 = 8;

/// Upper bound on a single `Frames` hold command (60 seconds at 60 Hz).
pub const MAX_HOLD_FRAMES: u32 = 3_600;

/// Upper bound on a single `Milliseconds` hold command (60 seconds).
pub const MAX_HOLD_MS: u32 = 60_000;

/// Bitmask of standard Switch controller buttons (`docs/architecture.md` §11.1).
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ButtonMask(u32);

impl ButtonMask {
    /// No buttons pressed.
    pub const NONE: Self = Self(0x0000);
    /// Face button A.
    pub const A: Self = Self(0x0001);
    /// Face button B.
    pub const B: Self = Self(0x0002);
    /// Face button X.
    pub const X: Self = Self(0x0004);
    /// Face button Y.
    pub const Y: Self = Self(0x0008);
    /// Left shoulder L.
    pub const L: Self = Self(0x0010);
    /// Right shoulder R.
    pub const R: Self = Self(0x0020);
    /// Left trigger ZL.
    pub const ZL: Self = Self(0x0040);
    /// Right trigger ZR.
    pub const ZR: Self = Self(0x0080);
    /// Plus / Start button.
    pub const PLUS: Self = Self(0x0100);
    /// Minus / Select button.
    pub const MINUS: Self = Self(0x0200);
    /// D-pad Up.
    pub const UP: Self = Self(0x0400);
    /// D-pad Down.
    pub const DOWN: Self = Self(0x0800);
    /// D-pad Left.
    pub const LEFT: Self = Self(0x1000);
    /// D-pad Right.
    pub const RIGHT: Self = Self(0x2000);
    /// Left stick click.
    pub const STICK_L: Self = Self(0x4000);
    /// Right stick click.
    pub const STICK_R: Self = Self(0x8000);

    /// Returns the raw bitmask value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Combines two button masks with bitwise OR.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` iff every bit in `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Parses a canonical button name (case-sensitive, matching control protocol conventions).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "A" => Some(Self::A),
            "B" => Some(Self::B),
            "X" => Some(Self::X),
            "Y" => Some(Self::Y),
            "L" => Some(Self::L),
            "R" => Some(Self::R),
            "ZL" => Some(Self::ZL),
            "ZR" => Some(Self::ZR),
            "Plus" => Some(Self::PLUS),
            "Minus" => Some(Self::MINUS),
            "Up" => Some(Self::UP),
            "Down" => Some(Self::DOWN),
            "Left" => Some(Self::LEFT),
            "Right" => Some(Self::RIGHT),
            "StickL" => Some(Self::STICK_L),
            "StickR" => Some(Self::STICK_R),
            _ => None,
        }
    }
}

/// Normalized analog stick axis stored in integer thousandths (`-1000..=1000`, zero NaN risk).
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StickAxis(i16);

impl StickAxis {
    /// Minimum normalized deflection (`-1.0`).
    pub const MIN_RAW: i16 = -1_000;
    /// Maximum normalized deflection (`+1.0`).
    pub const MAX_RAW: i16 = 1_000;
    /// Neutral center position (`0.0`).
    pub const CENTER: Self = Self(0);

    /// Constructs a validated [`StickAxis`] within `-1000..=1000`.
    #[must_use]
    pub const fn new(milli: i16) -> Option<Self> {
        if milli < Self::MIN_RAW || milli > Self::MAX_RAW {
            None
        } else {
            Some(Self(milli))
        }
    }

    /// Returns the raw integer thousandths (`-1000..=1000`).
    #[must_use]
    pub const fn get(self) -> i16 {
        self.0
    }
}

/// 2D analog stick state (`+y` is up).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StickState {
    /// Horizontal axis (`-1000..=1000`).
    pub x: StickAxis,
    /// Vertical axis (`-1000..=1000`, up is positive).
    pub y: StickAxis,
}

/// Explicit hold duration unit for [`InputCommand`] (`docs/architecture.md` §11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputDuration {
    /// Hold for `N` guest-presented frames (`1..=MAX_HOLD_FRAMES`).
    Frames(u32),
    /// Hold for `N` milliseconds (`1..=MAX_HOLD_MS`).
    Milliseconds(u32),
}

/// Validation failure returned by [`InputCommand::validate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputValidationError {
    /// Player slot is outside `0..MAX_PLAYERS`.
    InvalidPlayer(u8),
    /// Hold duration is zero.
    ZeroDuration,
    /// Hold duration exceeds the safety cap (`MAX_HOLD_FRAMES` or `MAX_HOLD_MS`).
    DurationTooLong(u32),
}

impl fmt::Display for InputValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlayer(p) => {
                write!(
                    f,
                    "player index {p} out of range (expected 0..{MAX_PLAYERS})"
                )
            }
            Self::ZeroDuration => f.write_str("input hold duration must be non-zero"),
            Self::DurationTooLong(n) => write!(f, "input hold duration {n} exceeds maximum bound"),
        }
    }
}

impl std::error::Error for InputValidationError {}

/// Value-based input hold command sent to the `hid` service (§11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputCommand {
    /// Zero-based controller slot (`0..MAX_PLAYERS`).
    pub player: u8,
    /// Buttons held during the window.
    pub buttons: ButtonMask,
    /// Optional left analog stick override.
    pub left_stick: Option<StickState>,
    /// Optional right analog stick override (e.g. EULA scrolling).
    pub right_stick: Option<StickState>,
    /// Explicit duration unit (`Frames` vs `Milliseconds`).
    pub hold: InputDuration,
}

impl InputCommand {
    /// Validates player slot and duration bounds at the control boundary.
    pub const fn validate(&self) -> Result<(), InputValidationError> {
        if self.player >= MAX_PLAYERS {
            return Err(InputValidationError::InvalidPlayer(self.player));
        }
        match self.hold {
            InputDuration::Frames(0) | InputDuration::Milliseconds(0) => {
                Err(InputValidationError::ZeroDuration)
            }
            InputDuration::Frames(n) if n > MAX_HOLD_FRAMES => {
                Err(InputValidationError::DurationTooLong(n))
            }
            InputDuration::Milliseconds(n) if n > MAX_HOLD_MS => {
                Err(InputValidationError::DurationTooLong(n))
            }
            InputDuration::Frames(_) | InputDuration::Milliseconds(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ButtonMask, InputCommand, InputDuration, InputValidationError, MAX_HOLD_FRAMES,
        MAX_HOLD_MS, MAX_PLAYERS, StickAxis, StickState,
    };

    #[test]
    fn button_mask_parses_all_buttons_and_unions_idempotently() {
        let mut combined = ButtonMask::NONE;
        for (name, expected) in [
            ("A", ButtonMask::A),
            ("B", ButtonMask::B),
            ("X", ButtonMask::X),
            ("Y", ButtonMask::Y),
            ("L", ButtonMask::L),
            ("R", ButtonMask::R),
            ("ZL", ButtonMask::ZL),
            ("ZR", ButtonMask::ZR),
            ("Plus", ButtonMask::PLUS),
            ("Minus", ButtonMask::MINUS),
            ("Up", ButtonMask::UP),
            ("Down", ButtonMask::DOWN),
            ("Left", ButtonMask::LEFT),
            ("Right", ButtonMask::RIGHT),
            ("StickL", ButtonMask::STICK_L),
            ("StickR", ButtonMask::STICK_R),
        ] {
            assert_eq!(ButtonMask::from_name(name), Some(expected));
            assert!(!combined.contains(expected));
            combined = combined.union(expected).union(expected);
            assert!(combined.contains(expected));
        }
        assert_eq!(combined.bits(), 0xFFFF);
        assert_eq!(ButtonMask::from_name("Unknown"), None);
    }

    #[test]
    fn stick_axis_and_input_command_enforce_explicit_bounds() {
        assert_eq!(StickAxis::CENTER.get(), 0);
        assert_eq!(StickAxis::new(-1_000).map(StickAxis::get), Some(-1_000));
        assert_eq!(StickAxis::new(1_000).map(StickAxis::get), Some(1_000));
        assert_eq!(StickAxis::new(-1_001), None);
        assert_eq!(StickAxis::new(1_001), None);

        let right_down = StickState {
            x: StickAxis::CENTER,
            y: StickAxis::new(-1_000).unwrap(),
        };
        let valid_frames = InputCommand {
            player: 0,
            buttons: ButtonMask::PLUS,
            left_stick: None,
            right_stick: Some(right_down),
            hold: InputDuration::Frames(MAX_HOLD_FRAMES),
        };
        assert_eq!(valid_frames.validate(), Ok(()));

        let valid_ms = InputCommand {
            player: MAX_PLAYERS - 1,
            buttons: ButtonMask::NONE,
            left_stick: Some(StickState::default()),
            right_stick: None,
            hold: InputDuration::Milliseconds(MAX_HOLD_MS),
        };
        assert_eq!(valid_ms.validate(), Ok(()));

        let bad_player = InputCommand {
            player: MAX_PLAYERS,
            ..valid_frames
        };
        assert_eq!(
            bad_player.validate(),
            Err(InputValidationError::InvalidPlayer(MAX_PLAYERS))
        );
        assert!(
            InputValidationError::InvalidPlayer(8)
                .to_string()
                .contains("player index 8")
        );

        let zero_frames = InputCommand {
            hold: InputDuration::Frames(0),
            ..valid_frames
        };
        assert_eq!(
            zero_frames.validate(),
            Err(InputValidationError::ZeroDuration)
        );
        let zero_ms = InputCommand {
            hold: InputDuration::Milliseconds(0),
            ..valid_frames
        };
        assert_eq!(zero_ms.validate(), Err(InputValidationError::ZeroDuration));
        assert_eq!(
            InputValidationError::ZeroDuration.to_string(),
            "input hold duration must be non-zero"
        );

        let too_long_frames = InputCommand {
            hold: InputDuration::Frames(MAX_HOLD_FRAMES + 1),
            ..valid_frames
        };
        assert_eq!(
            too_long_frames.validate(),
            Err(InputValidationError::DurationTooLong(MAX_HOLD_FRAMES + 1))
        );
        let too_long_ms = InputCommand {
            hold: InputDuration::Milliseconds(MAX_HOLD_MS + 1),
            ..valid_frames
        };
        assert_eq!(
            too_long_ms.validate(),
            Err(InputValidationError::DurationTooLong(MAX_HOLD_MS + 1))
        );
        assert!(
            InputValidationError::DurationTooLong(99_999)
                .to_string()
                .contains("99999")
        );
    }
}
