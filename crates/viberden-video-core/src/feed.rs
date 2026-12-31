//! What a decoder of the host was fed, so that a save state can bring another one to the same place.
//!
//! The pictures that later packets refer to are inside the decoder, and nothing reads them back.
//! They come from the packets since a key frame, so these are kept; a fresh decoder gets them again.
//! A decoder may still hold pictures from before the newest key frame, therefore the kept packets
//! begin at the newest one that is at least [`HELD_BACK`] packets old.

use std::collections::VecDeque;

use viberden_state::{SaveState, StateError};

use crate::codec::Codec;

/// More packets than any decoder of the host holds back before a picture comes out.
const HELD_BACK: usize = 32;
/// Beyond this the packets are dropped, and the video cannot be saved until the next key frame.
const MAX_BYTES: usize = 64 << 20;

/// One packet as the decoder got it.
#[derive(Debug, Clone, PartialEq, Eq, SaveState)]
pub(crate) struct FedPacket {
    pub(crate) bytes: Vec<u8>,
    pub(crate) submission_id: u64,
    is_key: bool,
}

/// The packets that a fresh decoder needs.
#[derive(Debug, Clone, Default, PartialEq, Eq, SaveState)]
pub(crate) struct DecoderFeed {
    packets: VecDeque<FedPacket>,
    bytes: usize,
    /// Packets that are needed are gone.
    has_gap: bool,
}

impl DecoderFeed {
    /// The decoder starts clean.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// The decoder gets `bytes`.
    pub(crate) fn push(&mut self, codec: Codec, bytes: Vec<u8>, submission_id: u64) {
        self.bytes = self.bytes.saturating_add(bytes.len());
        self.packets.push_back(FedPacket {
            is_key: starts_anew(codec, &bytes),
            bytes,
            submission_id,
        });
        let old = self.packets.len().saturating_sub(HELD_BACK);
        let begin = self.packets.iter().take(old.saturating_add(1));
        if let Some(begin) = begin.map(|packet| packet.is_key).rposition(|is_key| is_key)
            && self.packets.len() >= HELD_BACK
        {
            self.drop_first(begin);
            self.has_gap = false;
        }
        if self.bytes > MAX_BYTES {
            self.drop_first(self.packets.len());
            self.has_gap = true;
        }
    }

    fn drop_first(&mut self, count: usize) {
        for packet in self.packets.drain(..count.min(self.packets.len())) {
            self.bytes = self.bytes.saturating_sub(packet.bytes.len());
        }
    }

    /// The packets, unless some that are needed are gone.
    pub(crate) fn packets(&self) -> Result<impl Iterator<Item = &FedPacket>, StateError> {
        if self.has_gap {
            return Err(StateError::Unsupported(String::from(
                "a video whose last key frame is too long ago",
            )));
        }
        Ok(self.packets.iter())
    }
}

/// Whether nothing before `packet` matters for it and for what follows. A key frame that this does
/// not know only makes the kept packets more.
fn starts_anew(codec: Codec, packet: &[u8]) -> bool {
    match codec {
        // IDR.
        Codec::H264 => nal_units(packet).any(|first| first & 0x1F == 5),
        // BLA and IDR. Pictures around a CRA may refer to earlier ones.
        Codec::Hevc => nal_units(packet).any(|first| (16..=20).contains(&(first >> 1 & 0x3F))),
        Codec::Vp8 => packet.first().is_some_and(|first| first & 1 == 0),
        // Frame marker 2, not a repeated frame, frame type 0; profile 3 has one more bit.
        Codec::Vp9 => packet.first().is_some_and(|&first| {
            let flags = if first & 0x30 == 0x30 {
                first << 1
            } else {
                first
            };
            first >> 6 == 2 && flags & 0x0C == 0
        }),
        Codec::Av1 => av1_starts_anew(packet),
    }
}

/// The first byte of each NAL unit of an Annex B stream.
fn nal_units(packet: &[u8]) -> impl Iterator<Item = u8> {
    let starts = packet.windows(4).filter_map(|bytes| match *bytes {
        [0, 0, 1, first] => Some(first),
        _ => None,
    });
    starts
}

/// A sequence header, and then a shown key frame.
fn av1_starts_anew(mut unit: &[u8]) -> bool {
    let mut has_sequence = false;
    while let Some((&header, mut rest)) = unit.split_first() {
        if header & 0x04 != 0 {
            rest = rest.get(1..).unwrap_or_default();
        }
        let size = if header & 0x02 != 0 {
            let Some((size, after)) = leb128(rest) else {
                return false;
            };
            rest = after;
            size
        } else {
            rest.len()
        };
        let Some((payload, next)) = rest.split_at_checked(size) else {
            return false;
        };
        match header >> 3 & 0x0F {
            1 => has_sequence = true,
            // Not a repeated frame, frame type 0, shown.
            3 | 6 => return has_sequence && payload.first().is_some_and(|b| b >> 4 == 1),
            _ => {}
        }
        unit = next;
    }
    false
}

fn leb128(bytes: &[u8]) -> Option<(usize, &[u8])> {
    let mut value = 0_usize;
    for (at, &byte) in bytes.iter().enumerate().take(8) {
        let shift = u32::try_from(at).ok()?.checked_mul(7)?;
        value |= usize::from(byte & 0x7F).checked_shl(shift)?;
        if byte & 0x80 == 0 {
            return Some((value, bytes.get(at.checked_add(1)?..)?));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: [u8; 5] = [0, 0, 1, 0x65, 1];
    const INTER: [u8; 5] = [0, 0, 1, 0x41, 1];

    fn kept(feed: &DecoderFeed) -> Vec<u64> {
        let packets = feed.packets().unwrap();
        packets.map(|packet| packet.submission_id).collect()
    }

    #[test]
    fn packets_are_kept_from_a_key_frame_that_the_decoder_is_through_with() {
        let mut feed = DecoderFeed::default();
        for id in 0..100 {
            let bytes = if id % 20 == 0 { KEY } else { INTER };
            feed.push(Codec::H264, bytes.to_vec(), id);
            let kept = kept(&feed);
            assert_eq!(kept.last(), Some(&id));
            assert_eq!(kept[0] % 20, 0, "begins at a key frame");
            assert!(kept[0] == 0 || kept.len() >= 32, "{id}: {}", kept[0]);
            assert!(kept.len() < 32 + 20, "{id}: {}", kept[0]);
            assert_eq!(feed.bytes, kept.len() * 5);
        }
        feed.clear();
        assert_eq!(kept(&feed), [0_u64; 0]);
    }

    #[test]
    fn a_video_with_a_gap_cannot_be_saved_until_a_key_frame_is_old_enough() {
        let mut feed = DecoderFeed::default();
        feed.push(Codec::H264, KEY.to_vec(), 0);
        feed.push(Codec::H264, vec![0; MAX_BYTES], 1);
        assert!(feed.packets().is_err());
        feed.push(Codec::H264, KEY.to_vec(), 2);
        for id in 3..34 {
            assert!(feed.packets().is_err(), "{id}");
            feed.push(Codec::H264, INTER.to_vec(), id);
        }
        assert_eq!(kept(&feed).first(), Some(&2));
    }

    #[test]
    fn key_frames_are_known_by_codec() {
        let anew = |codec, packet: &[u8]| starts_anew(codec, packet);
        assert!(anew(Codec::H264, &[0, 0, 0, 1, 0x67, 9, 0, 0, 1, 0x65, 2]));
        assert!(!anew(Codec::H264, &[0, 0, 0, 1, 0x67, 9, 0, 0, 1, 0x41, 2]));
        assert!(anew(Codec::Hevc, &[0, 0, 1, 19 << 1, 1]));
        assert!(!anew(Codec::Hevc, &[0, 0, 1, 21 << 1, 1]));
        assert!(!anew(Codec::Hevc, &[0, 0, 1, 1 << 1, 1]));
        assert!(anew(Codec::Vp8, &[0x10]));
        assert!(!anew(Codec::Vp8, &[0x11]));
        assert!(anew(Codec::Vp9, &[0x82, 0x49]));
        assert!(!anew(Codec::Vp9, &[0x86]), "inter frame");
        assert!(!anew(Codec::Vp9, &[0x8A]), "repeated frame");
        assert!(anew(Codec::Vp9, &[0xB0]));
        assert!(!anew(Codec::Vp9, &[0xB2]), "inter frame of profile 3");
        let (delimiter, sequence) = ([0x12, 0], [0x0A, 2, 0, 0]);
        let unit = |frame: u8| [&delimiter[..], &sequence, &[0x32, 2, frame, 0]].concat();
        assert!(anew(Codec::Av1, &unit(0x10)));
        assert!(!anew(Codec::Av1, &unit(0x30)), "inter frame");
        assert!(!anew(Codec::Av1, &unit(0x00)), "hidden key frame");
        assert!(!anew(Codec::Av1, &[0x32, 2, 0x10, 0]), "no sequence header");
        assert!(!anew(Codec::Av1, &[0x0A, 200, 1]), "cut off");
    }
}
