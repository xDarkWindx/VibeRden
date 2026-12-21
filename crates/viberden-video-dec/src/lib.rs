//! Guest video decoding through `libavcodec` (H.264, VP8, VP9, HEVC, MPEG-4) and `libdav1d` (AV1)
//! (`unsafe-island`, `docs/architecture.md` §2).
//!
//! The `FFmpeg` structs stay behind the C bridge in `bridge/`; this crate only sees its ABI v1.
//! A decoder follows `libavcodec`'s send/receive model: one packet can yield zero, one or several
//! pictures, and pictures can come out after more input or only on drain. Builds without
//! `VIBERDEN_FFMPEG_DIR` have no backend, and [`Decoder::open`] fails with
//! [`DecoderError::BackendUnavailable`].

use std::fmt;

#[cfg(viberden_ffmpeg)]
mod ffi;
#[cfg_attr(
    all(not(viberden_ffmpeg), not(test)),
    expect(dead_code, reason = "used by the FFmpeg bridge")
)]
mod status;

use std::sync::atomic::{AtomicU64, Ordering};

/// Decoders open right now (diagnostic: a count that never returns to zero is a leak).
static LIVE_DECODERS: AtomicU64 = AtomicU64::new(0);

/// Number of [`Decoder`]s currently open.
#[must_use]
pub fn live_decoders() -> u64 {
    LIVE_DECODERS.load(Ordering::Relaxed)
}

/// Name of the linked backend (`ffmpeg`, or `none` when built without one).
pub const BACKEND: &str = env!("VIBERDEN_VIDEO_DEC_BACKEND");

/// Bitstream format of a decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Codec {
    /// H.264 / AVC, Annex B byte stream.
    H264,
    /// VP8 frames.
    Vp8,
    /// VP9 frames (superframes allowed).
    Vp9,
    /// H.265 / HEVC, Annex B byte stream.
    Hevc,
    /// MPEG-4 Part 2.
    Mpeg4,
    /// AV1 temporal units (OBUs), decoded by libdav1d.
    Av1,
}

impl Codec {
    /// libavcodec decoder name.
    #[must_use]
    pub const fn decoder_name(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Vp8 => "vp8",
            Self::Vp9 => "vp9",
            Self::Hevc => "hevc",
            Self::Mpeg4 => "mpeg4",
            Self::Av1 => "libdav1d",
        }
    }
}

/// Memory layout of a decoded picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelLayout {
    /// 8-bit Y, then U and V at half resolution in both axes.
    Yuv420p,
    /// 8-bit Y, then interleaved UV at half resolution.
    Nv12,
    /// 10-bit samples in little-endian `u16`, planar 4:2:0.
    Yuv420p10,
}

impl PixelLayout {
    #[cfg_attr(
        all(not(viberden_ffmpeg), not(test)),
        expect(dead_code, reason = "used by the FFmpeg bridge")
    )]
    const fn plane_count(self) -> usize {
        match self {
            Self::Nv12 => 2,
            Self::Yuv420p | Self::Yuv420p10 => 3,
        }
    }
}

/// A decoder failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecoderError {
    /// Built without a decoding backend.
    BackendUnavailable,
    /// The linked backend has no decoder for the codec.
    CodecUnavailable(Codec),
    /// The backend rejected the call (`code` is the `AVERROR` value).
    Backend { code: i32, message: String },
    /// A packet longer than the backend accepts (`i32::MAX` bytes).
    PacketTooLarge(usize),
    /// A picture in a pixel format the emulator does not convert (raw `AVPixelFormat`).
    UnsupportedFormat(i32),
    /// The backend returned a picture whose planes cannot be described safely.
    MalformedFrame,
    /// Caller-supplied output buffer cannot hold the decoded samples.
    BufferTooSmall,
}

impl fmt::Display for DecoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnavailable => write!(f, "no video decoding backend in this build"),
            Self::CodecUnavailable(codec) => {
                write!(
                    f,
                    "decoder `{}` not in the linked backend",
                    codec.decoder_name()
                )
            }
            Self::Backend { code, message } => write!(f, "decoder error {code}: {message}"),
            Self::PacketTooLarge(len) => write!(f, "packet of {len} bytes is too large"),
            Self::UnsupportedFormat(format) => write!(f, "unsupported pixel format {format}"),
            Self::MalformedFrame => write!(f, "decoder returned a malformed picture"),
            Self::BufferTooSmall => write!(f, "output buffer is too small for decoded samples"),
        }
    }
}

impl std::error::Error for DecoderError {}

/// Whether [`Decoder::send`] took the packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendOutcome {
    /// The packet was consumed (its bytes were copied).
    Accepted,
    /// Pictures must be received before this packet can be sent again; it was not consumed.
    Full,
}

/// One decoded picture, borrowed from the decoder until the next call on it.
#[derive(Debug)]
pub struct Frame<'a> {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Plane layout.
    pub layout: PixelLayout,
    /// Presentation timestamp given to [`Decoder::send`] with the packet that produced it.
    pub pts: i64,
    /// Full-range luma and chroma.
    pub full_range: bool,
    /// Plane bytes, `strides[i] * rows(i)` long each; unused planes are empty.
    pub planes: [&'a [u8]; 3],
    /// Bytes per row of each plane.
    pub strides: [usize; 3],
}

impl Frame<'_> {
    /// Rows of plane `index` for a picture of `height` rows.
    #[must_use]
    pub const fn plane_rows(index: usize, height: u32) -> u32 {
        if index == 0 {
            height
        } else {
            height.div_ceil(2)
        }
    }
}

/// Result of [`Decoder::receive`].
#[derive(Debug)]
pub enum Received<'a> {
    /// A decoded picture.
    Frame(Frame<'a>),
    /// No picture until more input is sent.
    NeedInput,
    /// Drained: every picture has been returned; [`Decoder::flush`] restarts the stream.
    End,
}

/// Version string of the linked backend, for the session log.
#[must_use]
pub fn backend_version() -> Option<String> {
    #[cfg(viberden_ffmpeg)]
    {
        Some(ffi::backend_version())
    }
    #[cfg(not(viberden_ffmpeg))]
    {
        None
    }
}

/// A libavcodec decoder for one stream. Owned by one thread at a time.
#[derive(Debug)]
pub struct Decoder {
    codec: Codec,
    #[cfg(viberden_ffmpeg)]
    raw: ffi::RawDecoder,
}

impl Decoder {
    /// Opens a decoder for `codec` with `threads` decoding threads (`0` = backend default).
    pub fn open(codec: Codec, threads: u32) -> Result<Self, DecoderError> {
        #[cfg(viberden_ffmpeg)]
        {
            let raw = ffi::RawDecoder::open(codec, threads)?;
            Ok(Self { codec, raw })
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            let _ = (codec, threads);
            Err(DecoderError::BackendUnavailable)
        }
    }

    /// Codec of this decoder.
    #[must_use]
    pub const fn codec(&self) -> Codec {
        self.codec
    }

    /// Sends one packet stamped `pts`. An empty packet is not an end of stream: use
    /// [`Self::drain`].
    pub fn send(&mut self, packet: &[u8], pts: i64) -> Result<SendOutcome, DecoderError> {
        if packet.is_empty() {
            return Ok(SendOutcome::Accepted);
        }
        #[cfg(viberden_ffmpeg)]
        {
            self.raw.send(packet, pts)
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            let _ = pts;
            Err(DecoderError::BackendUnavailable)
        }
    }

    /// Signals the end of the stream: the remaining pictures come out of [`Self::receive`],
    /// followed by [`Received::End`].
    pub fn drain(&mut self) -> Result<(), DecoderError> {
        #[cfg(viberden_ffmpeg)]
        {
            self.raw.drain()
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            Err(DecoderError::BackendUnavailable)
        }
    }

    /// Takes the next decoded picture, if any.
    pub fn receive(&mut self) -> Result<Received<'_>, DecoderError> {
        #[cfg(viberden_ffmpeg)]
        {
            self.raw.receive()
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            Err(DecoderError::BackendUnavailable)
        }
    }

    /// Drops every queued packet and picture and restarts the stream (also after a drain).
    pub fn flush(&mut self) {
        #[cfg(viberden_ffmpeg)]
        self.raw.flush();
    }
}

/// Describes the planes of a picture from the bridge's raw pointers and strides.
///
/// Returns `None` when a used plane has a negative stride or its length overflows.
#[cfg_attr(
    all(not(viberden_ffmpeg), not(test)),
    expect(dead_code, reason = "used by the FFmpeg bridge")
)]
fn plane_lengths(layout: PixelLayout, height: u32, strides: [i32; 3]) -> Option<[usize; 3]> {
    let mut out = [0_usize; 3];
    for (index, (slot, &stride)) in out.iter_mut().zip(strides.iter()).enumerate() {
        if index >= layout.plane_count() {
            break;
        }
        let stride = usize::try_from(stride).ok()?;
        let rows = usize::try_from(Frame::plane_rows(index, height)).ok()?;
        *slot = stride.checked_mul(rows)?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_lengths_follow_the_layout_and_reject_negative_strides() {
        assert_eq!(
            plane_lengths(PixelLayout::Yuv420p, 5, [64, 32, 32]),
            Some([320, 96, 96])
        );
        assert_eq!(
            plane_lengths(PixelLayout::Nv12, 4, [64, 64, 0]),
            Some([256, 128, 0])
        );
        assert_eq!(plane_lengths(PixelLayout::Yuv420p, 4, [64, -32, 32]), None);
        assert_eq!(Codec::Av1.decoder_name(), "libdav1d");
    }

    #[test]
    fn errors_name_what_failed() {
        let cases = [
            (
                DecoderError::BackendUnavailable,
                "no video decoding backend",
            ),
            (DecoderError::CodecUnavailable(Codec::Hevc), "`hevc`"),
            (
                DecoderError::Backend {
                    code: -22,
                    message: "Invalid argument".into(),
                },
                "-22: Invalid argument",
            ),
            (DecoderError::PacketTooLarge(9), "9 bytes"),
            (DecoderError::UnsupportedFormat(64), "format 64"),
            (DecoderError::MalformedFrame, "malformed"),
        ];
        for (error, needle) in cases {
            assert!(error.to_string().contains(needle), "{error}");
        }
    }
}

mod backend;
pub mod opus;
pub use backend::NativeBackend;
pub use opus::OpusDecoder;
