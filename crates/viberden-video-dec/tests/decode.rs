#![expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test helpers over a known fixture"
)]
//! Decodes real streams through the linked backend; without one, checks it fails closed.

use viberden_video_dec::{
    BACKEND, Codec, Decoder, DecoderError, Frame, PixelLayout, Received, SendOutcome,
};

fn le<const N: usize>(bytes: &[u8], at: usize) -> Option<[u8; N]> {
    bytes.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// Frames `(pts, payload)` of an IVF file (32-byte file header, 12-byte frame headers).
fn ivf_frames(bytes: &[u8]) -> Vec<(i64, &[u8])> {
    let mut out = Vec::new();
    let mut pos = le::<2>(bytes, 6).map_or(32, |b| usize::from(u16::from_le_bytes(b)));
    while let (Some(len), Some(pts)) = (le::<4>(bytes, pos), le::<8>(bytes, pos + 4)) {
        let len = u32::from_le_bytes(len) as usize;
        let Some(payload) = bytes.get(pos + 12..pos + 12 + len) else {
            break;
        };
        out.push((i64::from_le_bytes(pts), payload));
        pos += 12 + len;
    }
    out
}

const AV1_FIVE: &[u8] = include_bytes!("data/av1-five-frames.ivf");

/// The `FFmpeg` that Android builds link has no AV1 decoder. Only Switch 2 games need one.
const HAS_AV1: bool = cfg!(not(target_os = "android"));

/// Opens `codec`, or checks the no-backend build refuses it and returns `None`.
fn open_or_fail_closed(codec: Codec) -> Option<Decoder> {
    match Decoder::open(codec, 1) {
        Ok(decoder) => Some(decoder),
        Err(error) => {
            assert_eq!(BACKEND, "none", "{codec:?}: {error}");
            assert_eq!(error, DecoderError::BackendUnavailable);
            None
        }
    }
}

/// Checks the plane geometry of a 4:2:0 picture and returns the sum of its visible luma.
fn check_planes(frame: &Frame<'_>) -> u64 {
    assert_eq!(frame.layout, PixelLayout::Yuv420p);
    let widths = [
        frame.width,
        frame.width.div_ceil(2),
        frame.width.div_ceil(2),
    ];
    for (index, width) in widths.into_iter().enumerate() {
        let rows = Frame::plane_rows(index, frame.height) as usize;
        assert!(
            frame.strides[index] >= width as usize,
            "plane {index} stride"
        );
        assert_eq!(
            frame.planes[index].len(),
            frame.strides[index] * rows,
            "plane {index}"
        );
    }
    frame.planes[0]
        .chunks(frame.strides[0])
        .map(|row| {
            row[..frame.width as usize]
                .iter()
                .map(|&b| u64::from(b))
                .sum::<u64>()
        })
        .sum()
}

/// Receives every ready picture, recording `(pts, luma sum)`.
fn receive_all(decoder: &mut Decoder, out: &mut Vec<(i64, u64)>) -> bool {
    loop {
        match decoder.receive().unwrap() {
            Received::Frame(frame) => out.push((frame.pts, check_planes(&frame))),
            Received::NeedInput => return false,
            Received::End => return true,
        }
    }
}

#[test]
#[cfg_attr(target_os = "android", ignore = "needs AV1")]
fn av1_stream_decodes_every_frame_in_order_and_restarts_after_flush() {
    let Some(mut decoder) = open_or_fail_closed(Codec::Av1) else {
        return;
    };
    let frames = ivf_frames(AV1_FIVE);
    assert_eq!(frames.len(), 5);
    let mut rounds = Vec::new();
    for _ in 0..2 {
        let mut out = Vec::new();
        for &(pts, payload) in &frames {
            assert_eq!(decoder.send(payload, pts).unwrap(), SendOutcome::Accepted);
            assert!(!receive_all(&mut decoder, &mut out));
        }
        decoder.drain().unwrap();
        // Draining twice is harmless.
        decoder.drain().unwrap();
        assert!(receive_all(&mut decoder, &mut out));
        assert_eq!(
            out.iter().map(|f| f.0).collect::<Vec<_>>(),
            frames.iter().map(|f| f.0).collect::<Vec<_>>()
        );
        // A flush after a drain lets the same decoder play the stream again (looped movies).
        decoder.flush();
        rounds.push(out);
    }
    assert_eq!(rounds[0], rounds[1], "a replay decodes the same pictures");
    assert!(rounds[0].iter().all(|f| f.1 > 0), "pictures are not blank");
}

#[test]
#[cfg_attr(target_os = "android", ignore = "needs AV1")]
fn a_full_decoder_keeps_the_refused_packet_for_a_resend() {
    let Some(mut decoder) = open_or_fail_closed(Codec::Av1) else {
        return;
    };
    let frames = ivf_frames(AV1_FIVE);
    let mut out = Vec::new();
    let mut refused = 0;
    let mut next = frames.iter().peekable();
    while let Some(&&(pts, payload)) = next.peek() {
        match decoder.send(payload, pts).unwrap() {
            SendOutcome::Accepted => {
                next.next();
            }
            SendOutcome::Full => {
                refused += 1;
                assert!(!receive_all(&mut decoder, &mut out));
            }
        }
    }
    decoder.drain().unwrap();
    assert!(receive_all(&mut decoder, &mut out));
    assert!(
        refused > 0,
        "sending without receiving must fill the decoder"
    );
    assert_eq!(
        out.iter().map(|f| f.0).collect::<Vec<_>>(),
        frames.iter().map(|f| f.0).collect::<Vec<_>>()
    );
}

#[test]
#[cfg_attr(target_os = "android", ignore = "needs AV1")]
fn a_corrupt_packet_is_an_error_not_a_picture() {
    let Some(mut decoder) = open_or_fail_closed(Codec::Av1) else {
        return;
    };
    // An OBU header with the forbidden bit set and a size past the packet.
    let garbage = [0x92_u8, 0x7f, 0xff, 0xff, 0xff, 0x0f, 1, 2, 3];
    let sent = decoder.send(&garbage, 7);
    let outcome = sent.and_then(|_| {
        decoder.drain()?;
        decoder.receive().map(|r| matches!(r, Received::Frame(_)))
    });
    match outcome {
        Err(DecoderError::Backend { code, message }) => {
            assert!(code < 0);
            assert_ne!(message, "");
        }
        other => panic!("corrupt AV1 decoded as {other:?}"),
    }
}

#[test]
fn the_pinned_build_has_the_console_codecs() {
    let Some(_) = open_or_fail_closed(Codec::H264) else {
        return;
    };
    for codec in [Codec::H264, Codec::Vp8, Codec::Vp9] {
        assert!(Decoder::open(codec, 1).is_ok(), "{codec:?}");
    }
    assert_eq!(Decoder::open(Codec::Av1, 1).is_ok(), HAS_AV1);
    // The pinned FFmpeg 9.0.2 build has no HEVC or MPEG-4 Part 2 decoder.
    for codec in [Codec::Hevc, Codec::Mpeg4] {
        assert_eq!(
            Decoder::open(codec, 1).unwrap_err(),
            DecoderError::CodecUnavailable(codec)
        );
    }
    let version = viberden_video_dec::backend_version().unwrap();
    // A release number, or the commit of a build from the repository.
    assert!(version.chars().any(|c| c.is_ascii_digit()), "{version}");
}

#[test]
#[cfg_attr(target_os = "android", ignore = "needs AV1")]
fn native_stream_restarts_with_the_same_five_packed_pictures() {
    use viberden_video_core::{backend::VideoBackend, codec::Codec as GuestCodec};
    let backend = viberden_video_dec::NativeBackend;
    let opened = backend.open(GuestCodec::Av1, &[]);
    if BACKEND == "none" {
        assert!(opened.is_err());
        return;
    }
    let mut decoder = opened.unwrap();
    let mut rounds = Vec::new();
    for _ in 0..2 {
        let mut out = Vec::new();
        for (pts, packet) in ivf_frames(AV1_FIVE) {
            decoder
                .decode(packet, pts.try_into().unwrap(), &mut out)
                .unwrap();
        }
        decoder.drain(&mut out).unwrap();
        assert_eq!(out.len(), 5);
        assert!(
            out.iter()
                .all(viberden_video_core::backend::Picture::is_consistent)
        );
        assert_eq!(
            out.iter().map(|p| p.submission_id).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        rounds.push(out);
    }
    assert_eq!(rounds[0], rounds[1]);
}

/// Writes an H.264 bit string, most significant bit first.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    used: u32,
}

impl Bits {
    fn put(&mut self, value: u32, count: u32) {
        for bit in (0..count).rev() {
            if self.used == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= u8::from(value >> bit & 1 != 0) << (7 - self.used);
            self.used = (self.used + 1) % 8;
        }
    }

    /// `ue(v)`: an Exp-Golomb code.
    fn golomb(&mut self, value: u32) {
        let bits = 32 - (value + 1).leading_zeros();
        self.put(value + 1, 2 * bits - 1);
    }

    /// The stop bit and zeroes up to the next byte, behind a start code and `header`.
    fn unit(mut self, header: u8) -> Vec<u8> {
        self.put(1, 1);
        [&[0, 0, 0, 1, header], self.bytes.as_slice()].concat()
    }
}

/// The parameter sets of a 16x16 stream, and one picture whose samples are written as they are.
fn h264_raw_picture(samples: &[u8; 384]) -> (Vec<u8>, Vec<u8>) {
    let mut sequence = Bits::default();
    sequence.put(66, 8); // Baseline
    sequence.put(0, 8);
    sequence.put(10, 8); // Level 1
    sequence.golomb(0);
    sequence.golomb(0); // 4 bits of frame number
    sequence.golomb(2); // Pictures come out in the order they went in
    sequence.golomb(0);
    sequence.put(0, 1);
    sequence.golomb(0); // One macroblock wide
    sequence.golomb(0); // and one tall
    sequence.put(0b1000, 4); // Whole frames, no cropping, no VUI

    let mut picture = Bits::default();
    picture.golomb(0);
    picture.golomb(0);
    picture.put(0, 2); // CAVLC
    picture.golomb(0);
    picture.golomb(0);
    picture.golomb(0);
    picture.put(0, 3);
    picture.golomb(0);
    picture.golomb(0);
    picture.golomb(0);
    picture.put(0b100, 3); // The slice says how it is filtered

    let mut slice = Bits::default();
    slice.golomb(0);
    slice.golomb(7); // Only intra
    slice.golomb(0);
    slice.put(0, 4);
    slice.golomb(0);
    slice.put(0, 2);
    slice.golomb(0);
    slice.golomb(1); // Not filtered
    slice.golomb(25); // I_PCM: the samples follow, from the next byte on
    slice.used = 0;
    slice.bytes.extend_from_slice(samples);

    let sets = [sequence.unit(0x67), picture.unit(0x68)].concat();
    (sets, slice.unit(0x65))
}

#[test]
fn an_h264_picture_comes_out_with_the_samples_that_went_in() {
    use viberden_video_core::backend::{PicturePlanes, VideoBackend};
    // Never zero, so that no start code shows up inside the samples.
    let samples: [u8; 384] = std::array::from_fn(|at| u8::try_from(at % 219 + 16).unwrap());
    let (sets, slice) = h264_raw_picture(&samples);
    let opened =
        viberden_video_dec::NativeBackend.open(viberden_video_core::codec::Codec::H264, &sets);
    if BACKEND == "none" {
        assert!(opened.is_err());
        return;
    }
    let mut decoder = opened.unwrap();
    let mut out = Vec::new();
    decoder.decode(&slice, 9, &mut out).unwrap();
    decoder.drain(&mut out).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!((out[0].width, out[0].height), (16, 16));
    assert_eq!(out[0].submission_id, 9);
    let PicturePlanes::Yuv420 { y, u, v } = &out[0].planes else {
        panic!("{:?}", out[0].planes);
    };
    assert_eq!([y.as_slice(), u, v].concat(), samples);
}
