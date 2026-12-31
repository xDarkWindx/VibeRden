//! Codec selection from the name buffer a client passes to `Configure`, and H.264 framing.

/// A video bitstream format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum Codec {
    /// AV1 temporal units.
    Av1,
    /// VP9 frames.
    Vp9,
    /// VP8 frames.
    Vp8,
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    Hevc,
}

impl Codec {
    /// Short name for logs.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Av1 => "AV1",
            Self::Vp9 => "VP9",
            Self::Vp8 => "VP8",
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
        }
    }
}

/// What a `Configure` name buffer selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecSelection<'a> {
    /// A MIME name (`video/av1`, `video/av01`, `video/vp9`, `video/vp8`, `video/avc`,
    /// `video/hevc`), read up to its first zero byte.
    Named(Codec),
    /// H.264 codec-specific data (Annex B SPS/PPS or `avcC`) instead of a name.
    H264Extradata(&'a [u8]),
    /// An empty buffer.
    Empty,
    /// Anything else.
    Unknown,
}

/// Classifies a `Configure` name buffer.
#[must_use]
pub fn select_codec(buffer: &[u8]) -> CodecSelection<'_> {
    if buffer.is_empty() {
        return CodecSelection::Empty;
    }
    let name_len = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
    let name = buffer.get(..name_len).unwrap_or_default();
    let named = match name {
        b"video/av1" | b"video/av01" => Some(Codec::Av1),
        b"video/vp9" => Some(Codec::Vp9),
        b"video/vp8" => Some(Codec::Vp8),
        b"video/avc" => Some(Codec::H264),
        b"video/hevc" => Some(Codec::Hevc),
        _ => None,
    };
    match named {
        Some(codec) => CodecSelection::Named(codec),
        None if is_h264_extradata(buffer) => CodecSelection::H264Extradata(buffer),
        None => CodecSelection::Unknown,
    }
}

/// Whether `buffer` starts like H.264 codec-specific data: an Annex B NAL unit (3- or 4-byte
/// start code, forbidden bit clear, type `1..=23`) or an `avcC` record (version 1, reserved
/// bits set, at least one SPS).
#[must_use]
pub fn is_h264_extradata(buffer: &[u8]) -> bool {
    let nal_ok = |header: u8| header & 0x80 == 0 && (1..=23).contains(&(header & 0x1F));
    match buffer {
        [0, 0, 1, header, ..] | [0, 0, 0, 1, header, ..] => nal_ok(*header),
        [1, _, _, _, b4, b5, _, ..] => b4 & 0xFC == 0xFC && b5 & 0xE0 == 0xE0 && b5 & 0x1F > 0,
        _ => false,
    }
}

/// Rewrites an `avcC` record (ISO/IEC 14496-15 `AVCDecoderConfigurationRecord`) as Annex B
/// SPS and PPS units; `None` for anything else, or a record whose lengths run past its end.
#[must_use]
pub fn avcc_to_annex_b(record: &[u8]) -> Option<Vec<u8>> {
    let [1, _, _, _, _, sps_count, rest @ ..] = record else {
        return None;
    };
    let mut out = Vec::with_capacity(record.len().saturating_add(16));
    let mut rest = rest;
    let mut take_units = |count: usize, rest: &mut &[u8]| -> Option<()> {
        for _ in 0..count {
            let (len, tail) = rest.split_first_chunk::<2>()?;
            let len = usize::from(u16::from_be_bytes(*len));
            let unit = tail.get(..len)?;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(unit);
            *rest = tail.get(len..)?;
        }
        Some(())
    };
    take_units(usize::from(sps_count & 0x1F), &mut rest)?;
    let (&pps_count, mut after) = rest.split_first()?;
    take_units(usize::from(pps_count), &mut after)?;
    Some(out)
}

/// Returns H.264 input as Annex B: Annex B input as is, 4-byte length-prefixed units rewritten
/// with start codes, and anything that does not parse as either unchanged.
#[must_use]
pub fn to_annex_b(data: &[u8]) -> Vec<u8> {
    if data.starts_with(&[0, 0, 0, 1]) || data.starts_with(&[0, 0, 1]) {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len().saturating_add(16));
    let mut rest = data;
    while !rest.is_empty() {
        let Some((len, tail)) = rest.split_first_chunk::<4>() else {
            return data.to_vec();
        };
        let len = usize::try_from(u32::from_be_bytes(*len)).unwrap_or(usize::MAX);
        let Some(unit) = tail.get(..len).filter(|_| len != 0) else {
            return data.to_vec();
        };
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(unit);
        rest = tail.get(len..).unwrap_or_default();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_select_codecs_up_to_the_first_zero() {
        assert_eq!(
            select_codec(b"video/av1\0junk"),
            CodecSelection::Named(Codec::Av1)
        );
        assert_eq!(
            select_codec(b"video/av01"),
            CodecSelection::Named(Codec::Av1)
        );
        assert_eq!(
            select_codec(b"video/vp9\0"),
            CodecSelection::Named(Codec::Vp9)
        );
        assert_eq!(
            select_codec(b"video/vp8\0"),
            CodecSelection::Named(Codec::Vp8)
        );
        assert_eq!(
            select_codec(b"video/avc\0"),
            CodecSelection::Named(Codec::H264)
        );
        assert_eq!(
            select_codec(b"video/hevc\0"),
            CodecSelection::Named(Codec::Hevc)
        );
        assert_eq!(select_codec(b"video/av1x"), CodecSelection::Unknown);
        assert_eq!(select_codec(b""), CodecSelection::Empty);
        let sps = [0, 0, 0, 1, 0x67, 0x42];
        assert_eq!(select_codec(&sps), CodecSelection::H264Extradata(&sps));
        assert_eq!(Codec::Hevc.label(), "HEVC");
    }

    #[test]
    fn h264_extradata_shapes() {
        assert!(is_h264_extradata(&[0, 0, 1, 0x67]));
        assert!(is_h264_extradata(&[0, 0, 1, 0x01]));
        assert!(is_h264_extradata(&[0, 0, 1, 0x17]));
        assert!(!is_h264_extradata(&[0, 0, 1, 0x18]));
        assert!(!is_h264_extradata(&[0, 0, 1, 0x00]));
        assert!(!is_h264_extradata(&[0, 0, 1, 0x87]));
        assert!(is_h264_extradata(&[0, 0, 0, 1, 0x68]));
        assert!(!is_h264_extradata(&[0, 0, 0, 1, 0xE8]));
        assert!(is_h264_extradata(&[1, 0x42, 0, 0x1E, 0xFF, 0xE1, 0]));
        assert!(!is_h264_extradata(&[1, 0x42, 0, 0x1E, 0xFB, 0xE1, 0]));
        assert!(!is_h264_extradata(&[1, 0x42, 0, 0x1E, 0xFF, 0xC1, 0]));
        assert!(!is_h264_extradata(&[1, 0x42, 0, 0x1E, 0xFF, 0xE0, 0]));
        assert!(!is_h264_extradata(&[2, 0x42, 0, 0x1E, 0xFF, 0xE1, 0]));
    }

    #[test]
    fn avcc_records_become_annex_b_parameter_sets() {
        let record = [
            1, 0x42, 0, 0x1E, 0xFF, 0xE2, 0, 2, 0x67, 0xA, 0, 1, 0x67, 1, 0, 3, 0x68, 0xB, 0xC,
        ];
        assert_eq!(
            avcc_to_annex_b(&record).unwrap(),
            [
                0, 0, 0, 1, 0x67, 0xA, 0, 0, 0, 1, 0x67, 0, 0, 0, 1, 0x68, 0xB, 0xC
            ]
        );
        assert_eq!(avcc_to_annex_b(&record[..record.len() - 1]), None);
        assert_eq!(avcc_to_annex_b(&record[..12]), None);
        assert_eq!(avcc_to_annex_b(&[0, 0, 0, 1, 0x67, 0x42]), None);
        // Only the low five bits count SPS units.
        let mut flagged = record;
        flagged[5] = 0xE1;
        assert_eq!(avcc_to_annex_b(&flagged).unwrap(), [0, 0, 0, 1, 0x67, 0xA]);
    }

    #[test]
    fn length_prefixed_units_become_annex_b() {
        assert_eq!(
            to_annex_b(&[0, 0, 0, 2, 0x65, 0xAA, 0, 0, 0, 1, 0x41]),
            [0, 0, 0, 1, 0x65, 0xAA, 0, 0, 0, 1, 0x41]
        );
        assert_eq!(to_annex_b(&[0, 0, 1, 0x65]), [0, 0, 1, 0x65]);
        // A 3-byte start code is kept even where it would also parse as a 256-byte length.
        let mut three = vec![0, 0, 1, 0];
        three.extend_from_slice(&[7; 256]);
        assert_eq!(to_annex_b(&three), three);
        // A unit longer than the data, a zero length, or a short tail leaves the input alone.
        assert_eq!(to_annex_b(&[0, 0, 0, 9, 0x65]), [0, 0, 0, 9, 0x65]);
        assert_eq!(to_annex_b(&[0, 0, 0, 0, 0x65]), [0, 0, 0, 0, 0x65]);
        assert_eq!(
            to_annex_b(&[0, 0, 0, 1, 0x65, 0, 0]),
            [0, 0, 0, 1, 0x65, 0, 0]
        );
        assert_eq!(to_annex_b(&[0, 2, 1, 0x65, 0, 0]), [0, 2, 1, 0x65, 0, 0]);
        assert_eq!(to_annex_b(&[0, 2, 0x65]), [0, 2, 0x65]);
    }
}
