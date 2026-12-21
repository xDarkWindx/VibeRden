//! Settings the frontend changes while a game runs, and their packet between the two processes.
//!
//! The frontend sends the whole state on every change, so a lost packet is corrected by the next.

use viberden_policy::PresentFilterMode;

use crate::display::{AspectRatioMode, DisplayConfig, DockedMode, PresentAaMode};
use crate::input::ControllerStyle;

/// Opens a live control packet.
pub const LIVE_CONTROL_MAGIC: [u8; 4] = *b"VRLC";
/// Size of a live control packet: the magic, six fields and two zero bytes.
pub const LIVE_CONTROL_PACKET_SIZE: usize = 12;

/// Every setting a running game accepts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LiveControl {
    /// Upscaling filter.
    pub present_filter: PresentFilterMode,
    /// Anti-aliasing after the filter.
    pub present_aa: PresentAaMode,
    /// FSR sharpness, `0..=100`.
    pub fsr_sharpness_percent: u8,
    /// Shape of the picture in the window.
    pub aspect_ratio: AspectRatioMode,
    /// Controller the guest sees as player 1.
    pub controller: ControllerStyle,
    /// Docked or handheld console.
    pub docked_mode: DockedMode,
}

impl LiveControl {
    /// Collects the live part of a session's settings.
    #[must_use]
    pub fn new(display: &DisplayConfig, controller: ControllerStyle, docked: DockedMode) -> Self {
        Self {
            present_filter: display.present_filter,
            present_aa: display.present_aa,
            fsr_sharpness_percent: display.fsr_sharpness_percent,
            aspect_ratio: display.aspect_ratio,
            controller,
            docked_mode: docked,
        }
    }

    /// Returns `base` with this control's picture settings.
    #[must_use]
    pub const fn apply_to_display(self, base: DisplayConfig) -> DisplayConfig {
        DisplayConfig {
            present_filter: self.present_filter,
            present_aa: self.present_aa,
            fsr_sharpness_percent: self.fsr_sharpness_percent,
            aspect_ratio: self.aspect_ratio,
            ..base
        }
    }

    /// Encodes the packet, naming each choice by its position in the `ALL` list of its type.
    #[must_use]
    pub fn encode(self) -> [u8; LIVE_CONTROL_PACKET_SIZE] {
        let [m0, m1, m2, m3] = LIVE_CONTROL_MAGIC;
        [
            m0,
            m1,
            m2,
            m3,
            index_of(PresentFilterMode::ALL, self.present_filter),
            index_of(PresentAaMode::ALL, self.present_aa),
            self.fsr_sharpness_percent,
            index_of(AspectRatioMode::ALL, self.aspect_ratio),
            index_of(&ControllerStyle::ALL, self.controller),
            index_of(DockedMode::ALL, self.docked_mode),
            0,
            0,
        ]
    }

    /// Decodes a packet. An unknown choice refuses the whole packet instead of guessing one.
    #[must_use]
    pub fn decode(packet: [u8; LIVE_CONTROL_PACKET_SIZE]) -> Option<Self> {
        let [
            m0,
            m1,
            m2,
            m3,
            filter,
            aa,
            sharpness,
            aspect,
            controller,
            docked,
            0,
            0,
        ] = packet
        else {
            return None;
        };
        if [m0, m1, m2, m3] != LIVE_CONTROL_MAGIC || sharpness > crate::MAX_FSR_SHARPNESS_PERCENT {
            return None;
        }
        Some(Self {
            present_filter: at(PresentFilterMode::ALL, filter)?,
            present_aa: at(PresentAaMode::ALL, aa)?,
            fsr_sharpness_percent: sharpness,
            aspect_ratio: at(AspectRatioMode::ALL, aspect)?,
            controller: at(&ControllerStyle::ALL, controller)?,
            docked_mode: at(DockedMode::ALL, docked)?,
        })
    }
}

/// A value missing from its own list encodes as `u8::MAX`, which [`LiveControl::decode`] refuses.
fn index_of<T: Copy + PartialEq>(all: &[T], value: T) -> u8 {
    all.iter()
        .position(|v| *v == value)
        .and_then(|i| u8::try_from(i).ok())
        .unwrap_or(u8::MAX)
}

fn at<T: Copy>(all: &[T], index: u8) -> Option<T> {
    all.get(usize::from(index)).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: LiveControl = LiveControl {
        present_filter: PresentFilterMode::Fsr1,
        present_aa: PresentAaMode::Smaa,
        fsr_sharpness_percent: 35,
        aspect_ratio: AspectRatioMode::Force21x9,
        controller: ControllerStyle::GameCube,
        docked_mode: DockedMode::Handheld,
    };

    #[test]
    fn every_choice_survives_the_packet() {
        assert_eq!(LiveControl::decode(SAMPLE.encode()), Some(SAMPLE));
        for &present_filter in PresentFilterMode::ALL {
            for &aspect_ratio in AspectRatioMode::ALL {
                let c = LiveControl {
                    present_filter,
                    aspect_ratio,
                    ..SAMPLE
                };
                assert_eq!(LiveControl::decode(c.encode()), Some(c));
            }
        }
        for controller in ControllerStyle::ALL {
            for &docked_mode in DockedMode::ALL {
                for &present_aa in PresentAaMode::ALL {
                    let c = LiveControl {
                        controller,
                        docked_mode,
                        present_aa,
                        ..SAMPLE
                    };
                    assert_eq!(LiveControl::decode(c.encode()), Some(c));
                }
            }
        }
    }

    #[test]
    fn a_packet_with_any_unknown_byte_is_refused() {
        for i in 0..LIVE_CONTROL_PACKET_SIZE {
            let mut packet = SAMPLE.encode();
            packet[i] = 200;
            assert_eq!(LiveControl::decode(packet), None, "byte {i}");
        }
        let mut limit = SAMPLE.encode();
        limit[6] = 100;
        assert!(LiveControl::decode(limit).is_some());
        limit[6] = 101;
        assert_eq!(LiveControl::decode(limit), None);
    }

    #[test]
    fn only_the_live_fields_reach_the_display_config() {
        let base = DisplayConfig {
            background_rgba: [1, 2, 3, 4],
            ..DisplayConfig::default()
        };
        let shown = SAMPLE.apply_to_display(base);
        assert_eq!(shown.background_rgba, [1, 2, 3, 4]);
        assert_eq!(
            LiveControl::new(&shown, SAMPLE.controller, SAMPLE.docked_mode),
            SAMPLE
        );
    }
}
