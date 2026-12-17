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
    for codec in [Codec::H264, Codec::Vp8, Codec::Vp9, Codec::Av1] {
        assert!(Decoder::open(codec, 1).is_ok(), "{codec:?}");
    }
    // The pinned FFmpeg 9.0.2 build has no HEVC or MPEG-4 Part 2 decoder.
    for codec in [Codec::Hevc, Codec::Mpeg4] {
        assert_eq!(
            Decoder::open(codec, 1).unwrap_err(),
            DecoderError::CodecUnavailable(codec)
        );
    }
    let version = viberden_video_dec::backend_version().unwrap();
    assert!(
        version.contains('.') && version.chars().any(|c| c.is_ascii_digit()),
        "{version}"
    );
}

#[test]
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
