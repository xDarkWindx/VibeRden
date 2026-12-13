//! Strict hex color parsing (`#RRGGBB` and `#RRGGBBAA`) for Vibeden v1 themes.

use std::fmt;

/// Premultiplied-independent sRGB color with alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rgba {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
    /// Alpha channel (`0..=255`, `255` = opaque).
    pub a: u8,
}

impl Rgba {
    /// Constructs an opaque RGB color (`a = 255`).
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Constructs an RGBA color.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Parses `#RRGGBB` (opaque only).
    pub fn parse_rgb(raw: &str) -> Result<Self, ColorError> {
        let bytes = raw.as_bytes();
        if bytes.first() != Some(&b'#') || bytes.len() != 7 {
            return Err(ColorError::InvalidFormat);
        }
        let r = parse_hex_byte(bytes.get(1).copied(), bytes.get(2).copied())?;
        let g = parse_hex_byte(bytes.get(3).copied(), bytes.get(4).copied())?;
        let b = parse_hex_byte(bytes.get(5).copied(), bytes.get(6).copied())?;
        Ok(Self::rgb(r, g, b))
    }

    /// Parses `#RRGGBBAA` (explicit alpha required, e.g. `scrim`).
    pub fn parse_rgba_required(raw: &str) -> Result<Self, ColorError> {
        let bytes = raw.as_bytes();
        if bytes.first() != Some(&b'#') || bytes.len() != 9 {
            return Err(ColorError::InvalidFormat);
        }
        let r = parse_hex_byte(bytes.get(1).copied(), bytes.get(2).copied())?;
        let g = parse_hex_byte(bytes.get(3).copied(), bytes.get(4).copied())?;
        let b = parse_hex_byte(bytes.get(5).copied(), bytes.get(6).copied())?;
        let a = parse_hex_byte(bytes.get(7).copied(), bytes.get(8).copied())?;
        Ok(Self::new(r, g, b, a))
    }

    /// Parses either `#RRGGBB` or `#RRGGBBAA`.
    pub fn parse_hex(raw: &str) -> Result<Self, ColorError> {
        match raw.len() {
            7 => Self::parse_rgb(raw),
            9 => Self::parse_rgba_required(raw),
            _ => Err(ColorError::InvalidFormat),
        }
    }
}

/// Error returned when a color string violates `#RRGGBB` / `#RRGGBBAA` syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorError {
    /// Missing `#`, wrong length, or non-hexadecimal digit.
    InvalidFormat,
}

impl fmt::Display for ColorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected hex color #RRGGBB or #RRGGBBAA")
    }
}

impl std::error::Error for ColorError {}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b.wrapping_sub(b'0')),
        b'a'..=b'f' => Some(b.wrapping_sub(b'a').wrapping_add(10)),
        b'A'..=b'F' => Some(b.wrapping_sub(b'A').wrapping_add(10)),
        _ => None,
    }
}

fn parse_hex_byte(hi: Option<u8>, lo: Option<u8>) -> Result<u8, ColorError> {
    let h = hi.and_then(hex_nibble).ok_or(ColorError::InvalidFormat)?;
    let l = lo.and_then(hex_nibble).ok_or(ColorError::InvalidFormat)?;
    Ok(h.wrapping_mul(16).wrapping_add(l))
}
